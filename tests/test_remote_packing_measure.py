"""The packing measurement's procedure, on a loopback machine instead of a rented GPU."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from feedbax.web.app import create_app
from feedbax.contracts.jobs import LOCAL_TARGET_ID
from scripts.remote_packing_measure import (
    SPARSE_CHECKPOINTS, UNREACHABLE_UPDATES, Measure, PointTiming, ladder_with_midpoints, measured_step,
)
from scripts.remote_studio import StudioFailed
from tests.support.desktop_service import desktop_service
from tests.test_remote_resume_smoke import CEILING_MICROUSD, _loopback_owner

LADDER = (4, 2, 1)


def test_midpoints_lie_between_points_two_or_more_apart():
    assert ladder_with_midpoints((8, 4, 2, 1)) == [(4, 6), (2, 3), (1, None)]


class _FakeStudio:
    """Studio on This Mac running ``seeds`` as one step's runs, each advancing 16 updates per read; the run with seed
    ``fails`` ends failed at update ``at``."""

    poll_seconds = 0

    def __init__(self, seeds: list[str], *, fails: str, at: int) -> None:
        self.seeds, self.fails, self.at = seeds, fails, at
        self.jobs_: dict[str, dict] = {}
        self.stopped: list[list[str]] = []

    def open(self, folder):
        return "project"

    def rows(self, project, step):
        return [{"revision": "r", "key": {"variant": "default", "step": step, "row": f"seed={seed}"}} for seed in self.seeds]

    def run(self, project, body):
        for index, key in enumerate(body["run_keys"]):
            seed = key["row"].removeprefix("seed=")
            self.jobs_[f"job{index}"] = {
                "job_id": f"job{index}", "kind": "train", "stage_id": key["step"], "target": {"kind": "local"},
                "label": f"Step · {seed}", "status": "running", "progress": {"completed_updates": 0}, "reason": None,
            }
        return {"items": []}

    def jobs(self, project):
        for job in self.jobs_.values():
            if job["status"] != "running":
                continue
            job["progress"]["completed_updates"] += 16
            if job["label"].endswith(self.fails) and job["progress"]["completed_updates"] >= self.at:
                job.update(status="failed", reason="Traceback\njaxlib.XlaRuntimeError: CUDA_ERROR_ILLEGAL_ADDRESS")
        return [dict(job) for job in self.jobs_.values()]

    def stop(self, project, job_ids):
        self.stopped.append(list(job_ids))
        for job_id in job_ids:
            self.jobs_[job_id]["status"] = "stopped"

    def sessions(self, project):
        return {}

    def wait(self, what, read, *, until_ms=None):
        for _ in range(10_000):
            if (value := read()) is not None:
                return value
        raise StudioFailed(f"Timed out waiting for {what}.")


def test_a_swept_step_keeps_its_axes_and_runs_its_first_combination_once_per_seed():
    step = {
        "kind": "train",
        "sweep": {
            "axes": {"calibration": {"input": "budget"}, "arm": {"values": {"a": {}, "b": {}}}},
            "combination": {"manual": [{"calibration": "random/default", "arm": "a"}, {"calibration": "full/default", "arm": "b"}]},
        },
    }
    measured = measured_step(step, runs=3, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS)
    assert set(measured["sweep"]["axes"]) == {"calibration", "arm", "seed"}
    assert measured["sweep"]["combination"]["manual"] == [
        {"calibration": "random/default", "arm": "a", "seed": f"seed-{index}"} for index in range(3)
    ]


def test_a_failed_run_is_recorded_and_the_ladder_continues_with_the_runs_left():
    seeds = ["20261207", "20261208", "20261209", "20261210"]
    studio = _FakeStudio(seeds, fails="20261208", at=80)
    lines: list[str] = []
    measure = Measure(
        studio, None, Path("copy"), "step", LOCAL_TARGET_ID, None, ladder=(4, 2, 1), last_seed="20261210",
        timing=PointTiming(updates=48, probe=32, extend=300), log=lines.append,
    )
    assert measure.run() == 0, lines
    (failure,) = measure.failures
    assert (failure.seed, failure.error) == ("20261208", "jaxlib.XlaRuntimeError: CUDA_ERROR_ILLEGAL_ADDRESS"), lines
    assert failure.update is not None and failure.update < 80
    assert [point.slots for point in measure.points] == [3, 2, 1], lines
    assert all(point.updates >= (32 if point.probe else 48) for point in measure.points), lines
    last = [job for job in studio.jobs_.values() if job["label"].endswith("20261210")][0]
    assert last["progress"]["completed_updates"] >= 300 and last["job_id"] in studio.stopped[-1], lines
    assert any(line.startswith("RUN FAILED") and "20261208" in line for line in lines), lines


def _point_mass(folder: Path, runs: int) -> str:
    """The smoke's point-mass Train with ``runs`` seeds, written into ``folder``; its step."""
    from feedbax.contracts.project import Project
    from scripts.remote_studio import subject_project, write_project

    project = subject_project(updates=UNREACHABLE_UPDATES, interval=SPARSE_CHECKPOINTS).model_dump(
        mode="json", by_alias=True, exclude_unset=True,
    )
    (step,) = project["steps"]
    del project["steps"][step]["base"]["inline"]["seed"]
    project["steps"][step] = measured_step(
        project["steps"][step], runs=runs, updates=UNREACHABLE_UPDATES, every=SPARSE_CHECKPOINTS,
    )
    write_project(folder, Project.model_validate(project))
    return step


@pytest.mark.real_process(
    "The measurement script opens one loopback machine through Studio's HTTP API, admits four Trains at once, waits "
    "for each one's first update, stops them through Studio's Stop down the ladder and measures each point, then "
    "closes the machine."
)
def test_measurement_rehearsal_on_a_loopback_machine(host, tmp_path, monkeypatch):
    from functools import partial

    from feedbax.contracts.jobs import StudioSpendingBudget
    from tempfile import TemporaryDirectory

    from scripts.remote_studio import Machines, Studio, driver_holdings, driver_publications, open_window

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    owner, provider, profile, _, _ = _loopback_owner(tmp_path)
    owner.change_spending(StudioSpendingBudget(
        mode="budget", budget_microusd=CEILING_MICROUSD, expires_at_ms=int(time.time() * 1000) + 3_600_000,
    ))
    projects = tmp_path / "projects"
    folder = projects / "point-mass"
    step = _point_mass(folder, LADDER[0])
    lines: list[str] = []
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as short, desktop_service(
        create_app(projects_dir=projects, remote_runs=owner), control := Path(short) / "service.sock",
    ):
        studio = Studio(partial(open_window, control), poll_seconds=0.2, deadline_seconds=240)
        try:
            measure = Measure(
                studio, Machines(
                    partial(driver_holdings, tmp_path / "controller"), provider.remove, provider.inventory,
                    partial(driver_publications, tmp_path / "controller"),
                ),
                folder, step, profile.id, None, ladder=LADDER, spend_limit_microusd=CEILING_MICROUSD,
                timing=PointTiming(updates=6, probe=2, stall=60), log=lines.append, open_seconds=240,
            )
            code = measure.run()
            print(*lines, sep="\n")
        finally:
            studio.close_windows()
            owner.stop_collection()
    assert code == 0, lines
    assert measure.compile is not None and measure.compile.seconds >= 0, lines
    points = measure.points
    assert [point.slots for point in points] == [4, 3, 2, 1], lines
    assert all(len(point.rates) == point.slots and min(point.rates) > 0 for point in points), lines
    assert all(point.updates >= (2 if point.probe else 6) for point in points), lines
    assert not any(point.probe for point in points if point.slots != 3), lines
    assert not provider.inventory()
