"""Record the in-process tests: run bare `pytest` with the suite profile and keep the profile with the run's facts.

The 1-minute load average at the start and end is recorded to read the wall time by; it gates nothing.
`reaped_cpu_seconds` is the exact CPU of the pytest process tree that
was waited for; the profile's `cpu` adds the Hosts and job workers that left it.
It fails when a test not marked `real_process` spawned a Host or a Studio server, naming the test.
Records go to the shared test cache unless `--out` names a directory.
Arguments after `--` are passed to pytest, which is how a small selection is recorded.
"""

import argparse
from datetime import UTC, datetime
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from scripts.full_suite import repo_root_from, shared_cache_root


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

    summary = {
        "wall_seconds": round(wall, 1),
        "cpu_seconds": round(data.get("cpu", {}).get("cpu_seconds", float("nan")), 1),
        "start_load": round(start_load, 2),
        "end_load": round(end_load, 2),
        "returncode": result.returncode,
        "profile": str(profile),
    }
    print(json.dumps(summary))
    servers = {name: test["servers"] for name, test in data.get("tests", {}).items() if test.get("servers")}
    if servers:
        print("In-process tests spawned a Host or a Studio server:", file=sys.stderr)
        for name, roles in sorted(servers.items()):
            print(f"  {name}: {', '.join(roles)}", file=sys.stderr)
        return result.returncode or 1
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
