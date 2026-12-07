"""The memory a process charges the machine."""

import ctypes
import sys
from collections.abc import Callable

import psutil


def memory_reader() -> Callable[[int], int]:
    """A function of a pid that returns the memory it charges the machine, in bytes.

    On macOS that is the physical footprint (what `/usr/bin/time -l` reports as memory footprint),
    which keeps counting pages the kernel has compressed or swapped out; resident memory drops
    them, so under memory pressure it misses most of a process that holds memory without touching it.
    Elsewhere it is resident memory.
    """
    if sys.platform != "darwin":
        return lambda pid: psutil.Process(pid).memory_info().rss
    proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    # `struct rusage_info_v2`: a 16-byte uuid, then `uint64_t` fields; `ri_phys_footprint` is the eighth.
    buffer = (ctypes.c_uint64 * 20)()

    def footprint(pid: int) -> int:
        if proc_pid_rusage(pid, 2, buffer) != 0:
            raise OSError(ctypes.get_errno(), f"proc_pid_rusage({pid})")
        return buffer[2 + 7]

    return footprint
