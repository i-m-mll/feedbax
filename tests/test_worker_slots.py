"""Automatic pytest sessions share one pool of worker slots per machine."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "full_suite.py"
HOLDER = """
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("full_suite", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
held = module.admit_workers(int(sys.argv[3]), slots=14, directory=Path(sys.argv[2]), minimum=1)
print(len(held), flush=True)
sys.stdin.read()
"""


def load_full_suite():
    spec = importlib.util.spec_from_file_location("feedbax_full_suite_slots", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def hold_slots(directory: Path, count: int) -> subprocess.Popen[str]:
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(SCRIPT), str(directory), str(count)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == str(count)
    return holder


def test_a_session_takes_only_the_slots_others_leave_free(tmp_path: Path) -> None:
    full_suite = load_full_suite()
    holder = hold_slots(tmp_path, 8)
    try:
        held = full_suite.admit_workers(12, slots=14, directory=tmp_path, minimum=4)
        assert len(held) == 6
    finally:
        holder.kill()
        holder.wait()


def test_a_session_waits_for_slots_until_their_holder_dies(tmp_path: Path) -> None:
    full_suite = load_full_suite()
    holder = hold_slots(tmp_path, 12)
    waits: list[int] = []

    def kill_holder(free: int) -> None:
        waits.append(free)
        holder.kill()
        holder.wait()

    try:
        held = full_suite.admit_workers(
            12, slots=14, directory=tmp_path, minimum=4, on_wait=kill_holder
        )
    finally:
        holder.kill()
        holder.wait()
    assert waits == [2]
    assert len(held) == 12


def test_a_session_started_inside_an_admitted_session_does_not_wait(
    tmp_path: Path, monkeypatch
) -> None:
    full_suite = load_full_suite()
    monkeypatch.setenv(full_suite.SLOT_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(full_suite.os, "cpu_count", lambda: 14)
    monkeypatch.delenv(full_suite.AUTO_WORKER_ENV, raising=False)
    monkeypatch.delenv(full_suite.ADMITTED_ENV, raising=False)
    assert full_suite.auto_worker_count() == 12
    nested = load_full_suite()
    assert nested.auto_worker_count() == 1
