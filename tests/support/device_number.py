"""A stand-in for a macOS boot: every stat in the process reports the boot's device number for each volume, with
every other field unchanged, and `Boot.reboot` renumbers the volumes as the next boot does.

A test starts the first boot with `boot`, builds its service objects, calls `reboot`, and builds new ones on the same
home, as the processes of the next boot would. A device number given to `boot` is one a test can search for, to show
that nothing persisted it.
"""

from dataclasses import dataclass
import os

import pytest

from feedbax.contracts import project_io

FIRST_BOOT = 7_391_052_846_117
"""A device number that occurs nowhere else, so its decimal digits in a file mean the file recorded a device."""


@dataclass
class Boot:
    device: int

    def reboot(self) -> None:
        self.device += 1


def boot(monkeypatch: pytest.MonkeyPatch, device: int = FIRST_BOOT) -> Boot:
    """Report ``device`` as the device number of every stat until the test ends; `Path.stat` calls `os.stat`."""
    current = Boot(device)
    for module, name in ((os, "stat"), (os, "lstat"), (os, "fstat"), (project_io, "stat_at")):
        original = getattr(module, name)

        def renumbered(*args, _original=original, **kwargs) -> os.stat_result:
            info = _original(*args, **kwargs)
            fields = list(info)
            fields[2] = current.device
            extra = {name: getattr(info, name) for name in dir(info) if name.startswith("st_") and name != "st_dev"}
            return os.stat_result(fields, extra)

        monkeypatch.setattr(module, name, renumbered)
    return current
