"""Time the reads of one window of a running Studio: its first open, then each step in turn.

    make -C <this checkout> window-reads PROJECT="$PWD"     (from the folder that holds the project's .feedbax file)
    uv run python -m scripts.window_reads PROJECT_FOLDER [--home HOME] [--pace 4] [--json FILE]

It opens the project in a window of its own, in a browser nobody sees, on the Studio at the installed home or at HOME;
waits until the window has nothing left to read; opens the project again with the map's groups expanded, in that window's
copy only; opens each step, one every ``--pace`` seconds; and closes the window. For each read that took over a second it prints what Studio's own log says of it: the
CPU its handler used, and what it waited for.

It changes nothing in the project and starts no run. The window refuses every request that writes, so neither the
project nor Studio's settings and arrangement keep anything of it, and asks for no automatic run. While another window
shows the project, that window starts automatic runs as it always does. Studio notes that the project was used, and its
backend, and Host, start if they were not running.

``before`` is how long the request waited in the browser and on its way before the backend began on it: a browser sends
six at once. ``known waits`` and ``CPU`` are the request's own; ``process`` is the CPU of the whole backend meanwhile,
other requests and the compile included. ``not known`` is the time that is neither: where the process was busy meanwhile,
most of it is probably the interpreter lock, which no thread can time.

The window is a browser's, not the app's: it starts with the map's default arrangement and no remembered statuses.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

_WEB = Path(__file__).resolve().parents[1] / "web"
_SILENCE_SECONDS = 60
_LAST_SECONDS = 10
"""How long the logs must say nothing new, after the window has closed, for its given up requests to be over."""
_UNKNOWN = "what is not known"
_STAMP = r"(?P<at>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) "
_SLOW = re.compile(
    r"Slow request (?P<method>\S+) (?P<path>\S+): answered in (?P<took>[\d.]+) s; the answer began after .*?; "
    r"its handler used (?P<cpu>[\d.]+) s of CPU and waited for (?P<waits>.*?); "
    r"meanwhile the whole process used (?P<process>[\d.]+) s of CPU"
)


@dataclass(frozen=True)
class SlowRead:
    """One line of Studio's log about a slow request."""

    ended: float
    """When the line was written, at epoch seconds."""
    method: str
    path: str
    took: float
    cpu: float
    waits: dict[str, float]
    process: float

    @property
    def arrived(self) -> float:
        return self.ended - self.took

    @property
    def verdict(self) -> str:
        """What took most of its time."""
        most, seconds = max(self.waits.items(), key=lambda wait: wait[1])
        if self.cpu >= seconds:
            return "worked"
        if most == _UNKNOWN:
            return f"waited, {'process busy' if self.process >= 0.7 * self.took else 'process idle'}"
        return f"waited: {most}"


def slow_read(message: str, ended: float) -> SlowRead | None:
    """What a log message says of a slow request; None for any other message."""
    if (found := _SLOW.search(message)) is None:
        return None
    waits = {
        what: float(seconds) for what, seconds in re.findall(r"(?:^|, )(.+?) ([\d.]+) s(?=,|$)", found["waits"])
    }
    return SlowRead(
        ended, found["method"], found["path"], float(found["took"]), float(found["cpu"]), waits, float(found["process"]),
    )


def _lines(logs: Iterable[Path]) -> Iterable[tuple[float, str]]:
    """Each stamped line of ``logs``, with its time."""
    stamp = re.compile(_STAMP)
    for log in logs:
        for line in log.read_text(errors="replace").splitlines():
            if (found := stamp.match(line)) is not None:
                yield datetime.strptime(found["at"], "%Y-%m-%d %H:%M:%S,%f").timestamp(), line


def _slow(logs: Iterable[Path], since: float) -> list[SlowRead]:
    reads = (slow_read(line, at) for at, line in _lines(logs) if at >= since)
    return sorted((read for read in reads if read is not None), key=lambda read: read.arrived)


def _window(control: Path, project: Path, pace: float) -> dict:
    """What `web/scripts/window-reads.ts` measured in the project's window, and when each state of its ticket came."""
    from feedbax.desktop.control import held_ticket

    browser = subprocess.Popen(
        ["bun", "scripts/window-reads.ts"], cwd=_WEB, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    assert browser.stdin is not None and browser.stdout is not None
    try:
        if browser.stdout.readline() != "ready\n":
            raise SystemExit("The browser did not start; run `bun install` and `bunx playwright install chromium` in web/.")
        load, asked = os.getloadavg()[0], time.time()
        states: list[tuple[str, float]] = []
        with held_ticket(
            control, {"project_path": str(project)}, client="window-reads", timeout=_SILENCE_SECONDS,
            on_state=lambda state: states.append((state, time.time() - asked)),
        ) as ready:
            states.append(("ready", time.time() - asked))
            browser.stdin.write(json.dumps({"origin": ready["origin"], "ticket": ready["ticket"], "pace": pace}) + "\n")
            browser.stdin.close()
            answer = browser.stdout.readline()
        if browser.wait() or not answer:
            raise SystemExit("The window could not be read.")
    finally:
        if browser.poll() is None:
            browser.terminate()
    return json.loads(answer) | {"load": load, "asked_at": asked, "states": states}


def _before(read: SlowRead, window: dict) -> float | None:
    """How long the request of ``read`` was under way before it arrived: that of the page for the same path whose
    sending is closest to its arrival."""
    asked = [
        each for each in window["asked"]
        if (each["method"], each["path"]) == (read.method, read.path) and each["asked"] <= read.arrived + 0.1
    ]
    if not asked:
        return None
    nearest = min(asked, key=lambda each: abs(each.get("sent", each["asked"]) - read.arrived))
    return max(0.0, read.arrived - nearest["asked"])


def _table(reads: list[SlowRead], window: dict, start: float | None) -> None:
    print(f"  {'at s':>6} {'took':>6} {'before':>6} {'CPU':>6} {'process':>7} {'not known':>9}  {'':26} request, known waits")
    for read in reads:
        before = _before(read, window)
        waits = ", ".join(f"{what} {seconds:.1f}" for what, seconds in read.waits.items() if what != _UNKNOWN and seconds >= 0.05)
        path = re.sub(r"^/api/(projects/[^/]+/)?", "", read.path)
        print(
            f"  {'' if start is None else f'{read.arrived - start:.1f}':>6} {read.took:>6.1f} {'' if before is None else f'{before:.1f}':>6} {read.cpu:>6.1f} "
            f"{read.process:>7.1f} {read.waits.get(_UNKNOWN, 0):>9.1f}  {read.verdict:26} {read.method} {path}"
            + (f" ({waits})" if waits else "")
        )
    if not reads:
        print("  none")


def _report(window: dict, reads: list[SlowRead], service: list[SlowRead], again: list[str]) -> None:
    start, reopened, stepping = window["asked_at"], window["reopened"], window["stepping"]
    first = [read for read in reads if read.arrived < reopened]
    second = [read for read in reads if reopened <= read.arrived < stepping]
    later = [read for read in reads if read.arrived >= stepping]
    print(f"Load average {window['load']:.1f}. The backend was " + (
        "started for this window." if any(state == "starting" for state, _ in window["states"]) else "already running."
    ))
    print("The Service's states: " + ", ".join(f"{state} {seconds:.1f} s" for state, seconds in window["states"]))
    print(f"The map was drawn {window['drawn'] - start:.1f} s after the window was asked for, and had its last step's plan and status at "
          f"{window['settled'] - start:.1f} s. They arrive as events, so no read below waits for them.")
    print("Planning again after an update: " + (again[-1] if again else "the logs kept hold no line of it."))
    print(f"\nFirst open: {len(first)} slow reads" + (
        f", the last answered at {max(read.ended for read in first) - start:.1f} s" if first else ""
    ))
    _table(first, window, start)
    print(f"\nOpened again with its groups expanded: {len(second)} slow reads")
    _table(second, window, reopened)
    left = [each for each in window["asked"] if "abandoned" in each and each["asked"] >= stepping]
    print(
        f"\n{window['steps']} steps opened in {window['closing'] - stepping:.0f} s: {len(later)} slow reads; "
        f"the page gave up {len(left)} of {sum(each['asked'] >= stepping for each in window['asked'])} requests"
    )
    _table(later, window, stepping)
    print(f"\nThe Service: {len(service)} slow requests")
    _table(service, window, None)  # A held ticket is logged when its window closes, so its line does not say when it came.
    late = [
        each for each in window["asked"]
        if (each.get("sent") or each["asked"]) - each["asked"] > 1
    ]
    print(f"\nRequests that waited over 1 s in the browser before they were sent: {len(late)}")
    for each in late:
        print(f"  {each['sent'] - each['asked']:>6.1f} s  {each['method']} {each['route']}")
    print(f"Requests the window refused, as they write: {len(window['refused'])}")


def main() -> int:
    from feedbax.contracts.refusal import Refused
    from feedbax.desktop.backends import log_folder
    from feedbax.desktop.release import addressed_home
    from feedbax.desktop.service import StudioNotRunning, service_at
    from feedbax.project_environment import environment_root

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, help="the project's folder")
    parser.add_argument("--home", type=Path, help="the Studio data home (default: the installed one)")
    parser.add_argument("--pace", type=float, default=4, help="seconds between the steps opened")
    parser.add_argument("--json", type=Path, help="a file for everything measured")
    arguments = parser.parse_args()
    project = arguments.project.resolve()
    home = addressed_home(arguments.home.resolve() if arguments.home is not None else None)
    try:
        service = service_at(home)
        window = _window(service.control, project, arguments.pace)
    except (Refused, StudioNotRunning) as error:
        raise SystemExit(str(error)) from error
    backends = log_folder(home.paths, environment_root(project))
    started = time.monotonic()
    reads, quiet = _slow(backends.glob("*.log"), window["asked_at"]), time.monotonic()
    while time.monotonic() - quiet < _LAST_SECONDS and time.monotonic() - started < 10 * _SILENCE_SECONDS:
        time.sleep(1)
        if len(latest := _slow(backends.glob("*.log"), window["asked_at"])) != len(reads):
            reads, quiet = latest, time.monotonic()
    service_reads = _slow(home.paths.logs.glob("*.log"), window["asked_at"])
    again = [
        line for _, line in sorted([*_lines(backends.glob("*.log")), *_lines(home.paths.logs.glob("*.log"))])
        if "again after an update in" in line or ("again after the update" in line and str(project) in line)
    ]
    commit = service.health["runtime"].get("source_commit")
    print(f"Studio {commit[:10] if commit else 'of a checkout'}, {project}")
    _report(window, reads, service_reads, again)
    if arguments.json is not None:
        arguments.json.write_text(json.dumps(window | {
            "slow": [asdict(read) for read in reads], "service": [asdict(read) for read in service_reads], "again": again,
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
