"""The packing measurement's procedure, on a loopback machine instead of a rented GPU."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from feedbax.web.app import create_app
from scripts.remote_packing_measure import Measure, PointTiming, Subject, point_mass_subject
from tests.support.desktop_service import desktop_service
from tests.test_remote_resume_smoke import CEILING_MICROUSD, _loopback_owner

LADDER = (3, 2, 1)


@pytest.mark.real_process(
    "The measurement script opens one loopback machine through Studio's HTTP API, admits three Trains at once, "
    "stops them one by one through Studio's Stop and measures each point, then closes the machine."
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
    step = point_mass_subject(folder, LADDER[0])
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
                (Subject("point-mass", folder, step, profile.id, LADDER),), None,
                spend_limit_microusd=CEILING_MICROUSD, timing=PointTiming(discard=1, window=3, advance=5, cap=60),
                log=lines.append, open_seconds=240,
            )
            code = measure.run()
            print(*lines, sep="\n")
        finally:
            studio.close_windows()
            owner.stop_collection()
    assert code == 0, lines
    points = measure.points["point-mass"]
    assert [point.slots for point in points] == list(LADDER)
    assert all(len(point.rates) == point.slots and min(point.rates) > 0 for point in points), lines
    assert not provider.inventory()
