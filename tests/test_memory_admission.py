"""Jobs share the Host's memory for runs by claim and grant, in the order they ask.

Each job runs a mapped call in a real worker process, whose resident memory is part of its claim (`memory_worker`).
A test reads each job's prediction before it claims, and sets the pool from it.
"""

from functools import partial
import json
import os
import signal

import pytest

from feedbax.host import Job, memory
from tests.support import memory_worker
from tests.support.host import admit, job_row, wait_until

REPLICATES, TRIALS = 4, 128

pytestmark = pytest.mark.real_process(
    "A claim counts the resident memory of a real worker process, and a grant is released when that process ends."
)


def _start(host, control, *names):
    """Admit one job per name and return each one's claim: its whole need and its least, with what it holds."""
    jobs = [Job(name, "project", name, memory_worker.launch(control, REPLICATES, TRIALS)) for name in names]
    admit(host, "-".join(names), *jobs)
    claims = {}
    for name in names:
        prepared = json.loads(wait_until(partial(_read, control / f"{name}.prepared")))
        claims[name] = (prepared["held"] + prepared["need"], prepared["held"] + prepared["least"])
    return claims


def _read(path):
    return path.read_text() if path.exists() else None


def _ran(control, name):
    return json.loads(wait_until(lambda: _read(control / f"{name}.ran")))["block"]


def _phase(host, name):
    return (job_row(host, name)["phase"] or {}).get("phase")


def test_a_claim_that_does_not_fit_what_is_left_waits_for_the_first_to_end(local_host, tmp_path):
    claims = _start(local_host, tmp_path, "first", "second")
    (first, _), (_, second_least) = claims["first"], claims["second"]
    local_host.memory(limit=first + second_least // 2)
    memory_worker.claim(tmp_path, "first")
    assert _ran(tmp_path, "first") == {"replicates": REPLICATES, "trials": TRIALS}
    memory_worker.claim(tmp_path, "second")
    wait_until(lambda: _phase(local_host, "second") == memory.WAITING)
    assert not (tmp_path / "second.ran").exists()
    memory_worker.release(tmp_path, "first")
    wait_until(lambda: job_row(local_host, "first", "succeeded"))
    assert _ran(tmp_path, "second") == {"replicates": REPLICATES, "trials": TRIALS}
    memory_worker.release(tmp_path, "second")
    wait_until(lambda: job_row(local_host, "second", "succeeded"))


def test_a_claim_whose_least_fits_what_is_left_runs_at_once_in_smaller_blocks(local_host, tmp_path):
    claims = _start(local_host, tmp_path, "first", "second")
    (first, _), (second, second_least) = claims["first"], claims["second"]
    local_host.memory(limit=first + (second + second_least) // 2)
    memory_worker.claim(tmp_path, "first")
    _ran(tmp_path, "first")
    memory_worker.claim(tmp_path, "second")
    block = _ran(tmp_path, "second")
    assert block["trials"] < TRIALS and block["replicates"] == REPLICATES
    assert job_row(local_host, "first", "running") is not None
    for name in claims:
        memory_worker.release(tmp_path, name)
        wait_until(partial(job_row, local_host, name, "succeeded"))


def test_a_claim_whose_least_exceeds_the_pool_fails_with_the_problem_and_runs_nothing(local_host, tmp_path):
    (_, least), = _start(local_host, tmp_path, "alone").values()
    local_host.memory(limit=least // 2)
    memory_worker.claim(tmp_path, "alone")
    failed = wait_until(lambda: job_row(local_host, "alone", "failed"))
    assert failed["outcome"]["error"]["code"] == memory.REFUSED_CODE
    assert failed["outcome"]["error"]["message"] == memory.Refused(needed=least, budget=least // 2).error()["message"]
    assert not (tmp_path / "alone.ran").exists()


def test_a_killed_workers_grant_is_released(local_host, tmp_path):
    claims = _start(local_host, tmp_path, "first", "second")
    (first, _), (_, second_least) = claims["first"], claims["second"]
    local_host.memory(limit=first + second_least // 2)
    memory_worker.claim(tmp_path, "first")
    _ran(tmp_path, "first")
    memory_worker.claim(tmp_path, "second")
    wait_until(lambda: _phase(local_host, "second") == memory.WAITING)
    os.killpg(job_row(local_host, "first")["worker_pid"], signal.SIGKILL)
    _ran(tmp_path, "second")
    memory_worker.release(tmp_path, "second")
    wait_until(lambda: job_row(local_host, "second", "succeeded"))
