"""A job's log: one file per delivery, read by byte offset over its deliveries.

A tail read costs its `limit` whatever the log's length, the job's earlier deliveries or the Host's other jobs; a
waiting read returns when the worker prints; the worker's two streams reach one log in the order written.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import pytest

from feedbax.host import logs
from tests.support.host import admit, held_until_released, job_row, run_job, wait_until


def _deliveries(root: Path, job: str, sizes: list[int]) -> Path:
    """A job's deliveries under `root`, whose logs are lines of 14 bytes totalling about `sizes` bytes each."""
    for delivery, size in enumerate(sizes, start=1):
        directory = root / job / str(delivery)
        directory.mkdir(parents=True)
        (directory / logs.FILE).write_bytes(b"".join(b"%d:%011d\n" % (delivery, n) for n in range(size // 14)))
    return root / job


def test_a_tail_reads_only_its_limit_however_long_the_log_and_however_many_deliveries_and_jobs(tmp_path, monkeypatch):
    read: list[int] = []
    pread = os.pread

    def counted(descriptor, length, offset):
        data = pread(descriptor, length, offset)
        read.append(len(data))
        return data

    monkeypatch.setattr(logs.os, "pread", counted)
    cases = {
        "short": ([20_000], 0),
        "long": ([2_000_000], 0),
        "earlier deliveries": ([2_000_000] * 5 + [20_000], 0),
        "other jobs": ([20_000], 200),
    }
    costs = {}
    for name, (sizes, others) in cases.items():
        root = tmp_path / name
        for other in range(others):
            _deliveries(root, f"other-{other}", [20_000])
        directory = _deliveries(root, "job", sizes)
        for limit in (1024, 4096):
            read.clear()
            tail = logs.read(directory, limit=limit)
            costs[name, limit] = sum(read)
            assert tail["end"] == sum((directory / str(n) / logs.FILE).stat().st_size for n in range(1, len(sizes) + 1))
            lines = tail["text"].splitlines()
            assert lines[-1] == f"{len(sizes)}:{sizes[-1] // 14 - 1:011d}" and len(lines) >= limit // 14 - 1
    for limit in (1024, 4096):
        assert {cost for (_, each), cost in costs.items() if each == limit} == {limit}


def test_reads_by_offset_join_exactly_across_deliveries_and_characters(tmp_path):
    for delivery, text in enumerate(("état\n", "naïve ünïcode\n", "fin\n"), start=1):
        (tmp_path / "job" / str(delivery)).mkdir(parents=True)
        (tmp_path / "job" / str(delivery) / logs.FILE).write_text(text)
    directory = tmp_path / "job"
    whole = "état\nnaïve ünïcode\nfin\n"
    for limit in (1, 2, 3, 5):
        start, texts = 0, []
        while (page := logs.read(directory, start, limit))["end"] > start:
            texts.append(page["text"])
            start = page["end"]
        assert "".join(texts) == whole
    assert logs.read(directory, limit=8)["text"] == "fin\n"


@pytest.mark.real_process("A real job worker's two streams must reach one log, and a waiting read must return when it prints.")
def test_a_job_writes_its_two_streams_to_one_log_and_a_waiting_read_returns_when_it_prints(local_host, tmp_path):
    release = tmp_path / "release"
    job = run_job("printing", f"""
import sys
print("out line", flush=True)
print("err line", file=sys.stderr, flush=True)
{held_until_released(release)}print("after", flush=True)
""")
    admit(local_host, "printing", job)
    tail = wait_until(lambda: (page := local_host.job_log(job.id))["text"].endswith("err line\n") and page)
    assert tail["text"].splitlines()[-2:] == ["out line", "err line"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(local_host.job_log, job.id, start=tail["end"], wait=30)
        release.touch()
        assert waiting.result()["text"] == "after\n"
    wait_until(lambda: job_row(local_host, job.id, "succeeded"))
