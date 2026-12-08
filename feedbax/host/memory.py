"""The machine's memory for runs, shared among a Host's jobs by claim and grant.

A job claims before it executes what it predicted: the bytes it needs and the least it can run with, each counted
with what the process already holds. It appends a `memory_claim` event and waits for the Host's answer in its
delivery's `GRANT_FILE`. The Host grants claims in the order they were asked: a claim gets what it needs if that is
free, else what is free if that is at least its least, else it waits, and every later claim waits behind it. A claim
whose least exceeds the whole pool is refused at once. A grant is held until the attempt ends, however it ends, or
the job claims again.

The pool is the owner's "Memory for runs", or by default half the machine's memory; on a GPU, whose memory nothing
else uses, the device allocator's whole limit. On a CPU what the process holds is its resident memory; on a GPU it is
the device memory in use.

Code that runs with no delivery (a notebook, the CLI, a test) is granted what it needs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import ctypes
import itertools
import json
import os
import resource
import sys
import time
from typing import Any

from feedbax.host import progress
from feedbax.host.delivery import current_delivery
from feedbax.host.io import append
from feedbax.host.protocol import JsonObject

GRANT_FILE = "memory-grant.json"
WAITING = "waiting_for_memory"
CLAIM_EVENT = "memory_claim"
REFUSED_CODE = "memory_exceeds_budget"
POLL_SECONDS = 0.01
QUIET_SECONDS = 0.5
"""How long a claim waits before the job shows it is waiting; a grant from a pool with room arrives sooner."""
GIB = 2**30


@dataclass(frozen=True)
class Grant:
    """The bytes the work may add beyond what the process held when it claimed."""

    bytes: int


@dataclass(frozen=True)
class Refused:
    """The least the job can run with, counted with what the process holds, against the whole pool."""

    needed: int
    budget: int

    def error(self) -> dict[str, str]:
        """The failure a refused job reports, as its run's Problem."""
        return {
            "code": REFUSED_CODE,
            "message": f"Needs {_size(self.needed)} of memory; Memory for runs is {_size(self.budget)}.",
        }


def _size(count: int) -> str:
    return f"{count / GIB:.1f} GiB" if count >= GIB else f"{count / 2**20:.0f} MiB"


@dataclass(frozen=True)
class Stopped:
    """The job was asked to stop before its work started."""


_claims = itertools.count(1)


def claim(need: int, least: int, *, stopped: Callable[[], bool] | None = None) -> Grant | Refused | Stopped:
    """Claim `need` bytes, or at least `least`, beyond what the process holds, and wait for the Host's answer."""
    try:
        delivery = current_delivery()
    except KeyError:
        return Grant(need)
    held, device_limit = _held()
    number = next(_claims)
    data: JsonObject = {"claim": number, "need": held + need, "least": held + least}
    if device_limit is not None:
        data["device_limit"] = device_limit
    answer = delivery.event_log.with_name(GRANT_FILE)
    append(delivery.event_log, CLAIM_EVENT, data, sync=True)
    stopped = stopped or delivery.stop_file.exists
    reporter = progress.current()
    before, shown = reporter.phase_name, False
    started = time.monotonic()
    try:
        while True:
            try:
                granted = json.loads(answer.read_bytes())
            except FileNotFoundError:
                granted = None
            if granted is not None and granted["claim"] == number:
                if "refused" in granted:
                    return Refused(**granted["refused"])
                return Grant(granted["bytes"] - held)
            if stopped():
                return Stopped()
            if not shown and time.monotonic() - started >= QUIET_SECONDS:
                reporter.phase(WAITING)
                shown = True
            time.sleep(POLL_SECONDS)
    finally:
        if shown and before is not None:
            reporter.phase(before)


@dataclass(frozen=True)
class Claim:
    """A live claim as the Host holds it, in the order it was asked."""

    job: str
    need: int
    least: int
    granted: int | None
    device_limit: int | None = None


def decide(pool: int, claims: Sequence[Claim]) -> dict[str, int | Refused]:
    """The Host's answer to each waiting claim it can answer now: the bytes granted, or the refusal."""
    held = sum(claim.granted for claim in claims if claim.granted is not None)
    answers: dict[str, int | Refused] = {}
    queued = False
    for waiting in (claim for claim in claims if claim.granted is None):
        if waiting.least > pool:
            answers[waiting.job] = Refused(needed=waiting.least, budget=pool)
            continue
        if queued:
            continue
        free = pool - held
        if waiting.need <= free:
            granted = waiting.need
        elif waiting.least <= free:
            granted = free
        else:
            queued = True
            continue
        answers[waiting.job] = granted
        held += granted
    return answers


def pool(limit: int | None, claims: Sequence[Claim]) -> int:
    """The bytes the claims share: the owner's limit, else a GPU's whole allocator limit, else half the machine's
    memory."""
    if limit is not None:
        return limit
    devices = [claim.device_limit for claim in claims if claim.device_limit is not None]
    return max(devices) if devices else default_limit()


def compiled_bytes(compiled: Any, *, arguments: bool = True) -> int:
    """The bytes XLA reports a compiled program adds when it runs: its outputs and temporaries, and its arguments
    unless the process already holds them."""
    analysis = compiled.memory_analysis()
    if analysis is None:
        raise RuntimeError("The backend reports no memory analysis for a compiled program.")
    return (
        (analysis.argument_size_in_bytes if arguments else 0) + analysis.output_size_in_bytes
        + analysis.temp_size_in_bytes - analysis.alias_size_in_bytes
    )


def machine_bytes() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def default_limit() -> int:
    return machine_bytes() // 2


def resident_bytes() -> int:
    """The process's resident memory now."""
    if sys.platform == "darwin":
        info = _RusageInfo()
        if _libc().proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)):
            raise OSError(ctypes.get_errno(), "Could not read the process's resident memory")
        return info.resident_size
    with open("/proc/self/statm", "rb") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def peak_bytes() -> int:
    """The most the process has held: its peak resident memory, or on a GPU the device's peak in use."""
    jax = sys.modules.get("jax")
    if jax is not None and jax.default_backend() != "cpu":
        stats = jax.devices()[0].memory_stats() or {}
        if "peak_bytes_in_use" in stats:
            return int(stats["peak_bytes_in_use"])
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _held() -> tuple[int, int | None]:
    """What the process holds, and a GPU's allocator limit when the work runs on one."""
    jax = sys.modules.get("jax")
    if jax is not None and jax.default_backend() != "cpu":
        stats = jax.devices()[0].memory_stats() or {}
        if "bytes_limit" in stats:
            return int(stats["bytes_in_use"]), int(stats["bytes_limit"])
    return resident_bytes(), None


class _RusageInfo(ctypes.Structure):
    """`rusage_info_v0` of `<sys/resource.h>`."""

    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RusageInfo)]
    libc.proc_pid_rusage.restype = ctypes.c_int
    return libc
