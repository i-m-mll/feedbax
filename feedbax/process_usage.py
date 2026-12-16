"""What macOS has counted for a process, in all its threads: `proc_pid_rusage` of `<libproc.h>`."""

from __future__ import annotations

import ctypes
from functools import cache
import os
import sys


class ProcessUsage(ctypes.Structure):
    """`rusage_info_v4` of `<sys/resource.h>`. Its times are in the units of `mach_absolute_time`."""

    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        *((name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
            "phys_footprint", "proc_start_abstime", "proc_exit_abstime",
            "child_user_time", "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread", "diskio_byteswritten",
            "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background", "cpu_time_qos_utility",
            "cpu_time_qos_legacy", "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive",
            "billed_system_time", "serviced_system_time",
            "logical_writes", "lifetime_max_phys_footprint", "instructions", "cycles", "billed_energy",
            "serviced_energy", "interval_max_phys_footprint", "runnable_time",
        )),
    ]

    @property
    def ran_or_waited_for_core(self) -> float:
        """Seconds its threads ran or could have run and had no core, summed over them."""
        return self.runnable_time * _tick_seconds()

    @property
    def waited_for_core(self) -> float:
        """Seconds its threads could have run and had no core, summed over them."""
        return (self.runnable_time - self.user_time - self.system_time) * _tick_seconds()


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


@cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ProcessUsage)]
    libc.proc_pid_rusage.restype = ctypes.c_int
    return libc


@cache
def _tick_seconds() -> float:
    base = _Timebase()
    _libc().mach_timebase_info(ctypes.byref(base))
    return base.numer / base.denom / 1e9


def process_usage(pid: int | None = None) -> ProcessUsage:
    """The counts now of process ``pid``, or of this one. macOS only."""
    usage = ProcessUsage()
    if _libc().proc_pid_rusage(os.getpid() if pid is None else pid, 4, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), "Could not read the process's usage")
    return usage


def instructions_retired() -> int | None:
    """The instructions this process has retired in all its threads, where the system tells it."""
    return process_usage().instructions if sys.platform == "darwin" else None
