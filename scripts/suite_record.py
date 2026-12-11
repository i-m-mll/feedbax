"""Record the in-process tests: run bare `pytest` with the suite profile and keep the profile with the run's facts.

The 1-minute load average at the start and end is recorded to read the wall time by; it gates nothing.
`reaped_cpu_seconds` is the exact CPU of the pytest process tree that
was waited for; the profile's `cpu` adds the Hosts and job workers that left it.
It fails when a test not marked `real_process` spawned a Host or a Studio server, naming the test, and when a
worker's peak memory with its descendants exceeds what `admit` books for a worker of its group
(`booked_worker_memory`); a worker that ran a `real_process` test is a real-process worker.
It fails when the in-process tests' total wall time exceeds `MAX_WAITING_RATIO` times their total CPU time:
a process-wide leak once made them wait 73% of their time unnoticed.
Records go to the shared test cache unless `--out` names a directory.
Arguments after `--` are passed to pytest, which is how a small selection is recorded.
"""

import argparse
from datetime import UTC, datetime
import json
import os
import resource
import statistics
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from scripts.full_suite import GROUPS, Group, booked_worker_memory, repo_root_from, shared_cache_root


MAX_WAITING_RATIO = 1.5


def waiting_ratio(profile: dict[str, Any]) -> float | None:
    """The in-process tests' total wall time over their total CPU time; None when none used CPU."""
    tests = [test for test in profile.get("tests", {}).values() if not test.get("real_process")]
    cpu = sum(test.get("cpu_seconds", 0.0) for test in tests)
    return sum(test["seconds"] for test in tests) / cpu if cpu > 0 else None


def overbooked(profile: dict[str, Any], booked: dict[Group, int]) -> dict[str, tuple[int, int]]:
    """Each worker whose peak memory exceeds the booking of its group, with its peak and that booking."""
    real_process = {test["worker"] for test in profile.get("tests", {}).values() if test.get("real_process")}
    peaks = profile.get("memory", {}).get("worker_peak_memory_bytes", {})
    over = {}
    for worker, peak in peaks.items():
        booking = booked["real-process" if worker in real_process else "in-process"]
        if peak > booking:
            over[worker] = (peak, booking)
    return over


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record the in-process tests with its profile.")
    parser.add_argument(
        "--out", type=Path, help="Directory for profile.json, junit.xml and pytest.log."
    )
    args, pytest_args = parser.parse_known_args(argv)
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    repo_root = repo_root_from(Path.cwd())
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (args.out or shared_cache_root(repo_root) / "suite_records" / stamp).resolve()
    out.mkdir(parents=True, exist_ok=True)

    start_load = os.getloadavg()[0]
    profile = out / "profile.json"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "scripts.pytest_suite_profile",
        "--durations=0",
        f"--junitxml={out / 'junit.xml'}",
        *pytest_args,
    ]
    started = time.perf_counter()
    reaped_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (out / "pytest.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=repo_root,
            env={**os.environ, "FEEDBAX_SUITE_PROFILE_RAW": str(profile)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    wall = time.perf_counter() - started
    reaped = resource.getrusage(resource.RUSAGE_CHILDREN)
    reaped_cpu = (reaped.ru_utime - reaped_before.ru_utime) + (
        reaped.ru_stime - reaped_before.ru_stime
    )
    end_load = os.getloadavg()[0]

    data: dict[str, Any] = (
        json.loads(profile.read_text(encoding="utf-8")) if profile.exists() else {"complete": False}
    )
    data["record"] = {
        "start_load": start_load,
        "end_load": end_load,
        "wall_seconds": wall,
        "reaped_cpu_seconds": reaped_cpu,
        "returncode": result.returncode,
        "pytest_args": pytest_args,
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=False
        ).stdout.strip(),
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        ),
    }
    profile.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ratio = waiting_ratio(data)
    peaks = list(data.get("memory", {}).get("worker_peak_memory_bytes", {}).values())
    summary = {
        "wall_seconds": round(wall, 1),
        "cpu_seconds": round(data.get("cpu", {}).get("cpu_seconds", float("nan")), 1),
        "start_load": round(start_load, 2),
        "end_load": round(end_load, 2),
        "returncode": result.returncode,
        "max_worker_peak_gib": round(max(peaks, default=float("nan")) / 2**30, 2),
        "median_worker_peak_gib": round(statistics.median(peaks) / 2**30, 2) if peaks else float("nan"),
        "waiting_ratio": None if ratio is None else round(ratio, 2),
        "profile": str(profile),
    }
    print(json.dumps(summary))
    failed = False
    servers = {name: test["servers"] for name, test in data.get("tests", {}).items() if test.get("servers")}
    if servers:
        print("In-process tests spawned a Host or a Studio server:", file=sys.stderr)
        for name, roles in sorted(servers.items()):
            print(f"  {name}: {', '.join(roles)}", file=sys.stderr)
        failed = True
    over = overbooked(data, {group: booked_worker_memory(group) for group in GROUPS})
    if over:
        print("Workers exceeded the memory admit books for them:", file=sys.stderr)
        for worker, (peak, booking) in sorted(over.items()):
            print(f"  {worker}: {peak / 2**30:.2f} GiB, booked {booking / 2**30:.2f} GiB", file=sys.stderr)
        failed = True
    if ratio is not None and ratio > MAX_WAITING_RATIO:
        print(
            f"In-process tests waited: wall time is {ratio:.2f} times CPU time, above {MAX_WAITING_RATIO}.",
            file=sys.stderr,
        )
        failed = True
    return result.returncode or int(failed)


if __name__ == "__main__":
    sys.exit(main())
