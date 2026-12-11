"""Connect the production SSH/rsync Store transport to a local venue."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import sys

from feedbax.persistence.store_sync import RemoteStore, SSHStoreConnection
from tests.support.hang import HANG_SECONDS


@dataclass(frozen=True)
class LoopbackStore:
    endpoint: RemoteStore
    trace: Path
    disconnect: Path
    pace: Path
    """Holds `stall` to pass no bytes to the receiver, or a rate in bytes per second to pass them at."""

    def rsync_calls(self) -> tuple[str, ...]:
        return tuple(line for line in self.trace.read_text().splitlines() if "--server" in line)


def loopback_store(root: Path | str, directory: Path, *, download_gate: Path | None = None) -> LoopbackStore:
    directory.mkdir()
    trace = directory / "trace"
    disconnect = directory / "disconnect"
    pace = directory / "pace"
    ssh = directory / "ssh.py"
    ssh.write_text(f"HANG_SECONDS = {HANG_SECONDS}\n" + """import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import time

trace, disconnect, pace, download_gate, _, *args = sys.argv[1:]
with open(trace, "a") as log:
    log.write(shlex.join(shlex.split(" ".join(args))) + "\\n")
argv = shlex.split(" ".join(args))
if download_gate != "-" and "--server" in argv and "--sender" in argv:
    deadline = time.monotonic() + HANG_SECONDS
    while Path(download_gate).exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("The fixture did not release the download gate")
        time.sleep(.05)
receiving = "--server" in argv and "--sender" not in argv
if receiving and Path(pace).exists():
    rate = Path(pace).read_text()
    if rate == "stall":
        while select.select([sys.stdin], [], [], HANG_SECONDS)[0] and os.read(sys.stdin.fileno(), 65536):
            pass
        sys.exit(0)
    started, forwarded = time.monotonic(), 0
    receiver = subprocess.Popen(argv, stdin=subprocess.PIPE)
    while receiver.poll() is None:
        if not select.select([sys.stdin], [], [], .05)[0]:
            continue
        data = os.read(sys.stdin.fileno(), 65536)
        if not data:
            break
        try:
            receiver.stdin.write(data)
            receiver.stdin.flush()
        except BrokenPipeError:
            break
        forwarded += len(data)
        time.sleep(max(0, started + forwarded / float(rate) - time.monotonic()))
    try:
        receiver.stdin.close()
    except BrokenPipeError:
        pass
    sys.exit(receiver.wait(HANG_SECONDS))
fault = Path(disconnect)
if "--server" in argv and "--sender" not in argv and fault.exists():
    limit = int(fault.read_text())
    fault.unlink()
    with subprocess.Popen(argv, stdin=subprocess.PIPE) as receiver:
        while limit:
            if not select.select([sys.stdin], [], [], HANG_SECONDS)[0]:
                raise TimeoutError("rsync did not send the expected fixture bytes")
            data = os.read(sys.stdin.fileno(), min(limit, 65536))
            if not data:
                break
            receiver.stdin.write(data)
            receiver.stdin.flush()
            limit -= len(data)
        receiver.stdin.close()
        receiver.wait()
    sys.exit(74)
os.execvp(argv[0], argv)
""")
    return LoopbackStore(
        endpoint=RemoteStore(PurePosixPath(root), loopback_connection(directory, download_gate=download_gate), python=sys.executable),
        trace=trace,
        disconnect=disconnect,
        pace=pace,
    )


def loopback_connection(directory: Path, *, download_gate: Path | None = None) -> SSHStoreConnection:
    """The connection of the loopback transport ``loopback_store`` wrote into ``directory``, from any process."""
    return SSHStoreConnection("local-venue", ssh_argv=(
        sys.executable, str(directory / "ssh.py"), str(directory / "trace"), str(directory / "disconnect"),
        str(directory / "pace"), str(download_gate or "-"),
    ))
