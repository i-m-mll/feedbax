"""List and remove the Studio fixtures installed under ~/.feedbax-fixtures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from install import COMMAND_GUARD, UNINSTALL_LIMIT, _discard_stage
from seal import APP_NAME, LAUNCHER, MANIFEST, fixtures


@dataclass(frozen=True)
class Fixture:
    root: Path
    commit: str | None
    installed_at: float
    service: str | None

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def age_seconds(self) -> float:
        return time.time() - self.installed_at


def _running_label(manifest: dict) -> str | None:
    label = Path(manifest["resources"]["launch_agent"]).stem
    result = subprocess.run(
        ["/bin/launchctl", "print", f"gui/{os.getuid()}/{label}"],
        capture_output=True, text=True, timeout=5,
    )
    return label if result.returncode == 0 and "\tstate = running" in result.stdout else None


def installed() -> list[Fixture]:
    if not fixtures().is_dir():
        return []
    found = []
    for root in sorted(fixtures().iterdir()):
        if not root.is_dir() or root.name.startswith("."):
            continue
        release = root / APP_NAME / "Contents" / MANIFEST
        manifest = json.loads(release.read_bytes()) if release.is_file() else None
        found.append(Fixture(
            root=root,
            commit=manifest["source_commit"] if manifest else None,
            installed_at=root.stat().st_birthtime,
            service=_running_label(manifest) if manifest else None,
        ))
    return found


def remove(fixture: Fixture) -> None:
    """Stop and unregister the fixture with its own installer, then delete its folder."""
    app = fixture.root / APP_NAME
    if app.exists():
        subprocess.run(
            [app / "Contents" / LAUNCHER, "uninstall", app, "--jobs", "force"], check=True,
            timeout=UNINSTALL_LIMIT + COMMAND_GUARD,
        )
    if fixture.root.exists():
        _discard_stage(fixture.root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    removal = sub.add_parser("remove")
    target = removal.add_mutually_exclusive_group(required=True)
    target.add_argument("name", nargs="?")
    target.add_argument("--all", action="store_true")
    args = parser.parse_args()
    present = installed()
    if args.action == "list":
        for fixture in present:
            hours = fixture.age_seconds / 3600
            service = f"running {fixture.service}" if fixture.service else "no service running"
            print(f"{fixture.name}\t{(fixture.commit or 'no app')[:8]}\t{hours:.1f} h\t{service}")
        return
    selected = present if args.all else [fixture for fixture in present if fixture.name == args.name]
    if not args.all and not selected:
        parser.error(f"no fixture named {args.name!r} under {fixtures()}")
    for fixture in selected:
        remove(fixture)
        print(f"removed {fixture.name}")


if __name__ == "__main__":
    main()
