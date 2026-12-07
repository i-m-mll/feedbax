"""`wait_until` evaluates again as soon as the Host records a change."""

import threading
import time

from tests.support.host import admit, held_until_released, inline_job, job_row, token, wait_until


def test_a_change_the_host_records_wakes_the_wait_without_a_timed_step(inline_host, tmp_path, monkeypatch):
    release = tmp_path / "release"
    job = inline_job("woken", held_until_released(release))
    admit(inline_host, token("woken"), job)
    wait_until(lambda: job_row(inline_host, job.id, "running"))

    waiting = threading.current_thread()
    steps = []
    pause = time.sleep

    def counted(seconds):
        if threading.current_thread() is waiting:
            steps.append(seconds)
        pause(seconds)

    monkeypatch.setattr(time, "sleep", counted)

    def succeeded():
        release.touch()
        return job_row(inline_host, job.id, "succeeded")

    assert wait_until(succeeded)
    assert steps == []
