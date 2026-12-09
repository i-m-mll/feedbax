"""Every `Path.stat` reports another device number, as after a macOS boot, with every other field unchanged."""

import os
from pathlib import Path

import pytest


def renumber_devices(monkeypatch: pytest.MonkeyPatch, offset: int = 1) -> None:
    stat = Path.stat

    def renumbered(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        info = stat(path, follow_symlinks=follow_symlinks)
        fields = list(info)
        fields[2] = info.st_dev + offset
        extra = {name: getattr(info, name) for name in dir(info) if name.startswith("st_") and name != "st_dev"}
        return os.stat_result(fields, extra)

    monkeypatch.setattr(Path, "stat", renumbered)
