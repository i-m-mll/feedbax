"""Drive the installed Studio as its window does, and the RunPod machines it opens, for scripts that rent machines.

Shared by the remote resume smoke and the packing measurement.
"""

from __future__ import annotations

import argparse
import re
import shutil
import signal
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

import httpx

from feedbax.application.composition import load_application
from feedbax.application.stored_regions import StoredRegionRegistries
from feedbax.contracts.project import Project
from feedbax.contracts.project_io import ProjectConfiguration, dump_text_project
from feedbax.desktop.connection import Window
from feedbax.examples import load_shipped_projects
from feedbax.home import HOME_VARIABLE

if TYPE_CHECKING:
    from feedbax.desktop.release import AddressedHome
    from feedbax.contracts.jobs import RunPodMachine
    from feedbax.orchestration.session import ProviderResource

SUBJECT_STEP = "train"
SUBJECT_SEED = 20261206
APPROVAL_SECONDS = 300
"""An approval waits for the owner's Touch ID, then freezes and stages the project."""
TERMINAL = frozenset({"succeeded", "failed", "stopped", "interrupted", "corrupt", "removed"})
STOCK_REFUSAL = re.compile(r"no host on CUDA \S+ or newer is free|RunPod has no stock")
"""The quote refusals of ``RunPodAcquisition`` that mean stock vanished, so another quote may succeed."""


# Projects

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
    configuration = ProjectConfiguration(project=folder.name, store="results")
    regions = StoredRegionRegistries(load_application().bundle)
    for name, data in dump_text_project(project, configuration, registries=regions).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def copy_project(source: Path, folder: Path) -> None:
    """Copy an authored project without its Store."""
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("results"))


# Studio's HTTP API

class StudioFailed(RuntimeError):
    pass


class QuoteRefused(StudioFailed):
    @property
    def stock(self) -> bool:
        return STOCK_REFUSAL.search(str(self)) is not None


class RunsUnconfirmed(StudioFailed):
    """Starting the selection also starts these long runs, which the caller must name or confirm."""

    def __init__(self, run_keys: list[dict]) -> None:
        super().__init__(f"The selection also starts {len(run_keys)} long runs.")
        self.run_keys = run_keys


class OpeningFailed(StudioFailed):
    def __init__(self, session: UUID, reason: str, timeline: str) -> None:
        super().__init__(f"Machine {session} did not open: {reason}")
        self.timeline = timeline


class Interrupted(BaseException):
    """A signal asked the script to stop; teardown still runs."""


def open_window(control: Path, folder: Path) -> Window:
    """Open ``folder`` in Studio as its native client opens a window."""
    from feedbax.desktop.connection import SessionRefused, open_window as open_client
    from feedbax.contracts.refusal import Refused

    try:
        return open_client(
            control, {"project_folder": str(folder.resolve())}, client=Path(sys.argv[0]).name, timeout=120,
        )
    except Refused as error:
        raise StudioFailed(f"Studio refused to open {folder}: {error.refusals[0].text()}") from error
    except SessionRefused as error:
        raise StudioFailed(f"Studio refused the window session for {folder}: {error}") from error
    except OSError as error:
        raise StudioFailed(f"Studio's control socket did not answer: {error!r}") from error


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class Studio:
    """The routes the Studio window uses, each on the backend that serves its project."""

    open_window: Callable[[Path], Window]
    poll_seconds: float = 0.5
    deadline_seconds: float = 3600.0
    """How long a wait lasts that names no deadline of its own."""
    windows: dict[str, Window] = field(default_factory=dict)

    def _call(self, project: str, method: str, path: str, *expected: int, refused=StudioFailed, **request: Any) -> Any:
        try:
            response = self.windows[project].client.request(method, path, **request)
        except httpx.HTTPError as error:
            raise StudioFailed(f"{method} {path}: {error!r}") from error
        if response.status_code not in (expected or (200,)):
            raise refused(f"{method} {path}: HTTP {response.status_code} {response.text}")
        return response.json() if response.content else None

    def open(self, folder: Path) -> str:
        """Open ``folder`` in Studio; its project id."""
        window = self.open_window(folder)
        assert window.project is not None
        if (previous := self.windows.get(window.project)) is not None:
            previous.close()
        self.windows[window.project] = window
        return window.project

    def close_windows(self) -> None:
        for window in self.windows.values():
            window.close()
        self.windows.clear()

    def revision(self, project: str) -> str:
        return self._call(project, "POST", f"/api/projects/{project}/op/readProject", json={})["revision"]

    def variants(self, project: str, revision: str) -> list[str]:
        structure = self._call(project, "GET", f"/api/projects/{project}/plan-structure", params={"revision": revision})
        return [variant["id"] for variant in structure["window_map"]["variants"]]

    def rows(self, project: str, step: str) -> list[dict]:
        """The Train rows of ``step`` in every variant that has it, with their statuses read now."""
        revision = self.revision(project)
        structure = self._call(project, "GET", f"/api/projects/{project}/plan-structure", params={"revision": revision})
        variants = dict.fromkeys(
            address["variant"] for address in (*structure["window_map"]["steps"], *structure.get("pending", []))
            if address["step_id"] == step
        )
        return [
            row | {"revision": revision}
            for variant in variants
            for row in self._call(project, "GET", f"/api/projects/{project}/step-runs", params={
                "revision": revision, "variant": variant, "step": step,
            })["rows"]
        ]

    def row(self, project: str, step: str) -> dict:
        (row,) = self.rows(project, step)
        return row

    def quote(self, project: str, step: str, target: str, *, continues: str | None = None) -> dict:
        """Quote every run of ``step`` on the machine ``target``."""
        rows = self.rows(project, step)
        body = {"revision": rows[0]["revision"], "run_keys": [row["key"] for row in rows], "target": target}
        if continues is not None:
            body["continues"] = continues
        return self._call(
            project, "POST", f"/api/projects/{project}/train-runs/quote", refused=QuoteRefused, json=body, timeout=120,
        )

    def run(self, project: str, body: Mapping[str, Any]) -> dict:
        """Start saved rows on This Mac."""
        try:
            response = self.windows[project].client.post(f"/api/projects/{project}/train-runs", json=dict(body), timeout=120)
        except httpx.HTTPError as error:
            raise StudioFailed(f"POST train-runs: {error!r}") from error
        refusals = response.json().get("refusals", []) if response.status_code == 422 else []
        if unconfirmed := next((refusal for refusal in refusals if refusal["code"] == "runs_unconfirmed"), None):
            raise RunsUnconfirmed(unconfirmed["runs"])
        if response.status_code != 202:
            raise StudioFailed(f"POST train-runs: HTTP {response.status_code} {response.text}")
        return response.json()

    def approve(self, project: str, quote: dict) -> UUID:
        receipt = self._call(
            project, "POST", f"/api/projects/{project}/train-runs/approve", 202, json={"quote": quote["id"]},
            timeout=APPROVAL_SECONDS,
        )
        return UUID(receipt["session_id"])

    def stop(self, project: str, job_ids: Sequence[str]) -> None:
        """Stop ``job_ids`` at once, as Studio's Stop without waiting for a checkpoint."""
        self._call(project, "POST", "/api/jobs/stop", 202, json={"job_ids": list(job_ids), "mode": "force"})

    def resume_here(self, project: str, step: str, job_id: str, token: str) -> str:
        """Resume ``job_id``, an attempt of the one Train row of ``step``, on This Mac; the new attempt."""
        run = self.row(project, step)["key"]
        return self._call(
            project, "POST", f"/api/projects/{project}/jobs/{job_id}/resume", 202, json={"run": run, "token": token},
        )["job_id"]

    def _activity(self, project: str) -> dict:
        """The Activity of This Mac and of the machines, read as a window that shows the machines reads it."""
        return self._call(project, "GET", "/api/jobs", params={"project": project, "machines": True})

    def jobs(self, project: str) -> list[dict]:
        return self._activity(project)["jobs"]

    def job(self, project: str, job_id: str) -> dict | None:
        return next((job for job in self.jobs(project) if job["job_id"] == job_id), None)

    def spending(self, project: str) -> dict | None:
        """How machine spending is approved, and in budget mode what is spent and held."""
        return self._activity(project).get("spending")

    def sessions(self, project: str) -> dict[UUID, dict]:
        """The app's machines, as the window of ``project`` lists them."""
        listed = self._call(project, "GET", "/api/sessions")
        return {UUID(item["id"]): item for item in listed if item["id"] != "local"}

    def close(self, project: str, session: UUID, *, timeout: float = 60) -> None:
        self._call(project, "POST", f"/api/sessions/{session}/close", 204, timeout=timeout)

    def wait[T](self, what: str, read: Callable[[], T | None], *, until_ms: Callable[[], int | None] | None = None) -> T:
        """Poll ``read`` until it returns a value, until ``until_ms`` (Unix ms, read at each poll), or for
        ``deadline_seconds`` while it gives none."""
        fixed = now_ms() + int(self.deadline_seconds * 1000)
        while (value := read()) is None:
            limit = (until_ms() if until_ms is not None else None) or fixed
            if now_ms() > limit:
                raise StudioFailed(f"Timed out waiting for {what}.")
            time.sleep(self.poll_seconds)
        return value


def outside[T](what: str, read: Callable[[], T]) -> T:
    """``read`` from the app's records or the provider, whose failures are the script's."""
    try:
        return read()
    except Exception as error:
        raise StudioFailed(f"{what}: {type(error).__name__}: {error}") from error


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
    shell: Callable[[UUID, str], str] | None = None
    """Run a shell command on the session's machine over SSH, with Studio's identity; its standard output."""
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
        raise StudioFailed(f"{resource.kind} {resource.id} remains after {self.tries} deletions: {'; '.join(errors)}")

    def end(self, session: UUID) -> None:
        """Delete the session's machine at the provider, without Stop and without the Host's Close."""
        holding = outside("The session records", self.holdings).get(session)
        if holding is None or holding.venue is None:
            raise StudioFailed(f"Session {session} has no machine.")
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


def preflight(
    studio: Studio, project: str, machines: Machines, installation: Installation, *, commit: str,
    settle_seconds: float = 180,
) -> None:
    """Refuse to quote anything unless Studio is ``commit``, stays so while the script runs, spends within a budget
    with over an hour left, and nothing of an earlier run is open. A machine still closing is awaited first."""
    problems = []
    settled = now_ms() + int(settle_seconds * 1000)
    try:
        studio.wait(
            "machines that are closing to close",
            lambda: True if all(machine["state"] != "closing" for machine in studio.sessions(project).values()) else None,
            until_ms=lambda: settled,
        )
    except StudioFailed as error:
        problems.append(str(error))
    for what, read in (("installed", installation.installed_commit), ("running", installation.serving_commit)):
        if not (found := read()).startswith(commit):
            problems.append(f"the {what} Studio is {found[:12]}, not {commit}")
    spending = studio.spending(project) or {"mode": "none"}
    if spending["mode"] != "budget":
        problems.append(f"Studio's machine spending is {spending['mode']}, not a budget")
    elif spending["expires_at_ms"] - now_ms() <= 3_600_000:
        problems.append("Studio's machine budget ends within an hour")
    for session, machine in studio.sessions(project).items():
        if machine["state"] == "off":
            try:
                studio.close(project, session)
            except StudioFailed as error:
                problems.append(f"closing machine {session}, which is off: {error}")
    if listed := [f"{session} ({machine['state']})" for session, machine in studio.sessions(project).items() if machine["state"] != "off"]:
        problems.append(f"Studio lists machines that are not off: {', '.join(listed)}")
    if unclosed := [str(session) for session, holding in outside("The session records", machines.holdings).items() if not holding.closed]:
        problems.append(f"sessions are not closed: {', '.join(unclosed)}")
    if owned := [f"{item.kind} {item.id}" for item in outside("The provider inventory", machines.inventory) if item.intent is not None]:
        problems.append(f"the provider lists resources owned by Feedbax: {', '.join(owned)}")
    if problems:
        raise StudioFailed("Preflight: " + "; ".join(problems) + ".")


# Teardown

@dataclass(frozen=True)
class CloseTiming:
    queue_seconds: float = 60
    close_opening_seconds: float = 15
    close_seconds: float = 180


def close_sessions(
    studio: Studio, machines: Machines, sessions: Mapping[UUID, str], *, log: Callable[[str], None],
    timing: CloseTiming = CloseTiming(),
) -> list[str]:
    """Close every session in ``sessions``, each with the project it was quoted for, and delete at the provider
    whatever remains; each step runs whatever the previous one met. Returns what remains at the provider, as
    failures."""
    if not sessions:
        return []
    projects = set(sessions.values())

    def listing() -> dict[UUID, dict]:
        listed: dict[UUID, dict] = {}
        for project in projects:
            try:
                listed |= studio.sessions(project)
            except StudioFailed as error:
                log(f"Teardown: listing machines: {error}")
        return listed

    deadline = time.monotonic() + timing.queue_seconds
    while True:
        listed = listing()
        queued = [session for session in sessions if listed.get(session, {}).get("state") == "queued"]
        if not queued or time.monotonic() >= deadline:
            break
        time.sleep(studio.poll_seconds)
    if queued:
        log(f"Teardown: still queued after {timing.queue_seconds:g} s: {', '.join(map(str, queued))}")
    for session, project in sessions.items():
        if (machine := listed.get(session)) is None:
            log(f"Teardown: Studio does not list machine {session}.")
            continue
        opening = machine["state"] == "opening"
        try:
            studio.close(project, session, timeout=timing.close_opening_seconds if opening else timing.close_seconds)
        except StudioFailed as error:
            log(f"Teardown: closing {session}: {error}")
    try:
        for resource in machines.remaining(tuple(sessions)):
            log(f"Teardown: deleting {resource.kind} {resource.id} at the provider; its uncollected results are lost.")
            try:
                machines.delete(resource)
            except StudioFailed as error:
                log(f"Teardown: {error}")
        still = machines.remaining(tuple(sessions))
    except StudioFailed as error:
        return [f"Teardown could not check the provider: {error}. Check RunPod now."]
    if still:
        return [f"Provider resources remain: {', '.join(f'{item.kind} {item.id}' for item in still)}. Delete them now."]
    log(f"No machine or secret remains of {len(sessions)} sessions.")
    return []


class TearsDown(Protocol):
    tearing_down: bool


@contextmanager
def signals_tear_down(run: TearsDown) -> Iterator[None]:
    """While ``run`` runs, SIGTERM, SIGHUP and SIGINT stop it and run its teardown; during teardown they wait."""
    def interrupt(number: int, _frame: Any) -> None:
        if not run.tearing_down:
            raise Interrupted(signal.Signals(number).name)

    numbers = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    previous = {number: signal.signal(number, interrupt) for number in numbers}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


# The installed Studio and its RunPod account

def add_home_arguments(parser: argparse.ArgumentParser) -> None:
    """The Studio home a script acts on, which it must name: a script never defaults to the installed one."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--home", type=Path, help="a Studio home that has its own Service, such as a private one under test")
    group.add_argument("--installed", action="store_true",
                       help="the installed Studio: its real RunPod account, controller and spend")


def studio_home(arguments: argparse.Namespace) -> AddressedHome:
    """The home ``--home`` or ``--installed`` names."""
    from feedbax.desktop.release import addressed_home

    home = addressed_home(arguments.home)
    if arguments.installed and not home.installed:
        raise StudioFailed(f"--installed names the installed Studio, but {HOME_VARIABLE} names {home.paths.instance_root}.")
    return home


def runpod_machines(
    home: AddressedHome, targets: Sequence[str], *, check: Callable[[str, RunPodMachine], None],
) -> Machines:
    """The RunPod account, the machines ``targets`` and the session records of the installed Studio, read as Studio
    reads them; ``check`` refuses a machine the caller cannot use. The account's key belongs to the installed Studio,
    so ``home`` must be it."""
    from feedbax.desktop.machines import read_machines
    from feedbax.desktop.remote_runs import runpod_credentials, runpod_root, studio_ssh_identity
    from feedbax.orchestration.runpod import SubprocessRunPodTransport
    from feedbax.orchestration.runpod_session_provider import RunPodAcquisition
    from feedbax.persistence.ssh_store import SSHStoreConnection

    if not home.installed:
        raise StudioFailed("RunPod machines are the installed Studio's: use --installed.")
    paths = home.paths
    added = read_machines(paths.settings).machines
    for target in targets:
        if (machine := added.get(target)) is None:
            raise StudioFailed(f"Studio has no machine {target}. Add one in Studio or with `feedbax runpod machines --add`.")
        check(target, machine)
    api_key = runpod_credentials(installed_release()).read()
    if not api_key:
        raise StudioFailed("Studio has no RunPod account. Connect one with `feedbax runpod connect`.")
    root = runpod_root(paths)
    acquisition = RunPodAcquisition(
        root / "provider", SubprocessRunPodTransport(), api_key=api_key, identity=studio_ssh_identity(paths),
    )
    controller = root / "controller"
    holdings = partial(driver_holdings, controller)

    def shell(session: UUID, command: str) -> str:
        holding = outside("The session records", holdings).get(session)
        venue = holding.venue if holding is not None else None
        if venue is None:
            raise StudioFailed(f"Session {session} has no machine.")
        endpoint = outside("The machine's SSH endpoint", lambda: acquisition.endpoint(venue))
        connection = SSHStoreConnection(endpoint.host, endpoint.ssh_argv, timeout_seconds=30)
        return outside(f"A command on machine {session}", lambda: connection.run(["sh", "-c", command], b"").decode())

    return Machines(
        holdings, acquisition.remove, acquisition.inventory, partial(driver_publications, controller), shell=shell,
    )


INSTALLED_APP = Path.home() / "Applications" / "Feedbax Studio.app"


def installed_release():
    from feedbax.desktop.release import Release

    return Release.load(INSTALLED_APP / "Contents")


def installed_studio(control: Path) -> Installation:
    """The installed app's release and its running service."""
    from feedbax.desktop.control import call_operation

    def serving() -> str:
        try:
            return call_operation(control, "health")["runtime"]["source_commit"]
        except OSError as error:
            raise StudioFailed(f"Studio's control socket did not answer: {error!r}") from error

    return Installation(lambda: installed_release().document["source_commit"], serving)


def commit_argument(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{7,40}", value):
        raise argparse.ArgumentTypeError("a commit of 7 to 40 lowercase hex digits")
    return value
