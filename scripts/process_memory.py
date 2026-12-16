"""The memory a process charges the machine."""

import sys
from collections.abc import Callable

import psutil

from feedbax.process_usage import process_usage


def memory_reader() -> Callable[[int], int]:
    """A function of a pid that returns the memory it charges the machine, in bytes.

    On macOS that is the physical footprint (what `/usr/bin/time -l` reports as memory footprint),
    which keeps counting pages the kernel has compressed or swapped out; resident memory drops
    them, so under memory pressure it misses most of a process that holds memory without touching it.
    Elsewhere it is resident memory.
    """
    if sys.platform != "darwin":
        return lambda pid: psutil.Process(pid).memory_info().rss
    return lambda pid: process_usage(pid).phys_footprint
