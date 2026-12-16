"""Process groups in the states a signal finds them in."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

import psutil

from tests.support.hang import HANG_SECONDS
from tests.support.host import wait_until


@contextmanager
def group_with_an_unreaped_member() -> Iterator[subprocess.Popen]:
    """The running leader of a group whose other process has exited and is not reaped before the block ends. Once the
    leader has ended and is reaped, macOS refuses to signal the group."""
    leader = subprocess.Popen(["/bin/sleep", str(HANG_SECONDS)], process_group=0)
    member = subprocess.Popen(["/usr/bin/true"], process_group=leader.pid)
    try:
        wait_until(lambda: psutil.Process(member.pid).status() == psutil.STATUS_ZOMBIE)
        yield leader
    finally:
        leader.kill()
        leader.wait()
        member.wait()
