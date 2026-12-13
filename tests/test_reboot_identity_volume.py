"""A project on a volume that is mounted again keeps its id, as every volume is after a macOS boot."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest

from feedbax.desktop.control import call_ticket
from feedbax.desktop.release import addressed_home
from feedbax.desktop.service import service_at
from tests.support.hang import HANG_SECONDS
from tests.support.home_service import end_service
from tests.support.desktop_project_open import write_train


@contextmanager
def _mounted(image: Path, mountpoint: Path) -> Iterator[Path]:
    subprocess.run(
        ["hdiutil", "attach", "-nobrowse", "-noverify", "-mountpoint", str(mountpoint), str(image)],
        check=True, capture_output=True, timeout=HANG_SECONDS,
    )
    try:
        yield mountpoint
    finally:
        subprocess.run(["hdiutil", "detach", str(mountpoint)], check=True, capture_output=True, timeout=HANG_SECONDS)


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS disk images are a macOS facility")
@pytest.mark.real_process(
    "the kernel must assign the volume a new device number when its image is attached again, and a Service started "
    "after that must restore the window saved before it",
)
def test_a_window_on_a_remounted_volume_restores_with_its_id(tmp_path):
    """Caught: a saved window refused as moved after a reboot, because its folder's identity held the device number.

    Measured floor 9 s on an M-series Mac (9 Dec 2026): two Service starts and six `hdiutil` calls."""
    image, occupant = tmp_path / "volume.dmg", tmp_path / "occupant.dmg"
    for path in (image, occupant):
        subprocess.run(
            ["hdiutil", "create", "-size", "16m", "-fs", "APFS", "-volname", path.stem, str(path)],
            check=True, capture_output=True, timeout=HANG_SECONDS,
        )
    mountpoint = tmp_path / "volume"
    mountpoint.mkdir()
    (tmp_path / "occupant").mkdir()
    with TemporaryDirectory(prefix="fbx-", dir="/tmp") as studio_root:
        home = addressed_home(Path(studio_root).resolve())
        with _mounted(image, mountpoint):
            device = mountpoint.stat().st_dev
            write_train(mountpoint / "project")
            try:
                opened = call_ticket(
                    service_at(home).control, {"project_folder": str(mountpoint.resolve() / "project")},
                    timeout=HANG_SECONDS,
                )
            finally:
                end_service(home.paths)
        # The occupant takes the freed device number, so the kernel gives the volume another, as a boot can.
        with _mounted(occupant, tmp_path / "occupant"), _mounted(image, mountpoint):
            assert mountpoint.stat().st_dev != device
            try:
                restored = call_ticket(service_at(home).control, {
                    "project_folder": opened["folder"]["path"], "folder_inode": opened["folder"]["inode"],
                }, timeout=HANG_SECONDS)
            finally:
                end_service(home.paths)
    assert restored["project"] == opened["project"] and restored["folder"] == opened["folder"]
