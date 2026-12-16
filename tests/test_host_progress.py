"""The progress reporter: the fraction of nested counts, how often it reports, and the time left it estimates."""

import pytest

from feedbax.host.progress import INTERVAL, Reporter


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _reporter() -> tuple[Reporter, _Clock, list[tuple[str, dict]]]:
    """A reporter in its running phase, on a clock the test moves, with the events it appends."""
    clock = _Clock()
    events: list[tuple[str, dict]] = []
    reporter = Reporter(lambda kind, data: events.append((kind, dict(data))), clock=clock, wall=clock)
    reporter.phase("running")
    return reporter, clock, events


def _progress(events) -> list[dict]:
    return [data for kind, data in events if kind == "progress"]


def test_nested_counts_give_the_fraction_of_the_whole_and_name_the_outermost():
    reporter, clock, events = _reporter()
    with reporter.counting(4) as outer:
        outer.advance(1)
        with reporter.counting(10) as inner:
            inner.advance(5)
            assert reporter.fraction() == pytest.approx((1 + 0.5) / 4)
            clock.now += INTERVAL
            inner.advance(5)
        outer.advance(1)
        assert reporter.fraction() == pytest.approx(2 / 4)
    reports = _progress(events)
    assert (reports[0]["fraction"], reports[0]["completed"], reports[0]["total"]) == (0, 0, 4)
    assert reports[-1]["fraction"] == pytest.approx(0.5)
    assert {(report["completed"], report["total"]) for report in reports} <= {(0, 4), (1, 4), (2, 4)}


def test_a_count_spanning_several_outer_units_divides_all_of_them():
    reporter, _, _ = _reporter()
    with reporter.counting(10) as outer:
        outer.advance(2)
        with reporter.counting(4, span=4) as inner:
            inner.advance(1)
            assert reporter.fraction() == pytest.approx((2 + 1) / 10)
            inner.advance(3)
            assert reporter.fraction() == pytest.approx((2 + 4) / 10)
        outer.advance(4)
        assert reporter.fraction() == pytest.approx(6 / 10)


def test_a_count_not_shown_moves_the_fraction_and_is_not_the_count_named():
    reporter, clock, events = _reporter()
    with reporter.counting(100, shown=False) as steps:
        clock.now += 1
        steps.advance(50)
    (*_, last) = _progress(events)
    assert (last["fraction"], last["completed"], last["total"]) == (0.5, 0, 0)


def test_reports_are_at_most_one_an_interval_and_include_the_first_and_the_last():
    reporter, clock, events = _reporter()
    total = 1000
    with reporter.counting(total) as count:
        for _ in range(total):
            clock.now += 0.01
            count.advance()
    reports = _progress(events)
    assert len(reports) <= clock.now / INTERVAL + 2
    assert reports[0]["completed"] == 0 and reports[-1]["completed"] == total and reports[-1]["fraction"] == 1


def test_a_count_closed_by_an_error_does_not_report_again():
    reporter, clock, events = _reporter()
    with pytest.raises(RuntimeError), reporter.counting(10) as count:
        clock.now += INTERVAL / 2
        count.advance()
        raise RuntimeError
    assert [report["completed"] for report in _progress(events)] == [0]


def test_the_time_left_at_a_constant_rate_is_within_a_tenth_of_the_truth():
    reporter, clock, events = _reporter()
    total, step = 200, 0.25
    with reporter.counting(total) as count:
        for done in range(1, total):
            clock.now += step
            count.advance()
            report = _progress(events)[-1]
            if report["completed"] == done and done > 1:
                assert report["remaining_seconds"] == pytest.approx((total - done) * step, rel=0.1)


def test_no_time_left_is_estimated_before_the_fraction_first_moves():
    reporter, clock, events = _reporter()
    with reporter.counting(10) as count:
        clock.now += 1
        count.advance(0)
        clock.now += 1
        count.advance(1)
    first, second, *_ = _progress(events)
    assert "remaining_seconds" not in first and "remaining_seconds" not in second


def test_the_time_left_follows_a_tripled_rate_within_three_seconds():
    reporter, clock, events = _reporter()
    total, step = 1000, 0.1
    with reporter.counting(total) as count:
        for _ in range(300):
            clock.now += step
            count.advance()
        changed = clock.now
        while clock.now < changed + 3:
            clock.now += step / 3
            count.advance()
        report = _progress(events)[-1]
    assert report["remaining_seconds"] == pytest.approx((total - report["completed"]) * step / 3, rel=0.1)


def test_time_outside_the_running_phase_does_not_slow_the_rate():
    reporter, clock, events = _reporter()
    total = 100
    with reporter.counting(total) as count:
        for done in range(1, 51):
            clock.now += 1
            count.advance()
        reporter.phase("compiling")
        clock.now += 1000
        reporter.phase("running")
        clock.now += 1
        count.advance()
    report = _progress(events)[-1]
    assert report["remaining_seconds"] == pytest.approx(total - 51, rel=0.1)


def test_a_reporter_with_nowhere_to_report_counts_quietly():
    reporter = Reporter(None)
    with reporter.counting(2) as count:
        count.advance(2)
        assert reporter.fraction() == 1


@pytest.mark.parametrize("kind", ["train", "evaluate", "analyze"])
def test_a_running_attempt_of_any_kind_is_starting_until_its_work_runs_and_then_shows_since_when(kind):
    from feedbax.contracts.jobs import JobStatus
    from feedbax.jobs import _project_activity

    def activity(phase: dict | None, progress: dict | None = None):
        job = {
            "id": "attempt", "project": "project", "request": f"{kind}:request", "continues": None, "continued": False,
            "state": "running", "phase": phase, "progress": progress, "outcome": None, "checkpoint": None,
            "delivery": "delivery", "resumable": False, "submitted_at_ms": 1, "ended_at_ms": None,
            "data": {"run_key": "run", "stage_id": "step", "scenario_id": "base", "label": "Step · run", "coordinates": {}},
        }
        return _project_activity(job, result=True, seen=False, earlier_definition=False, actor=None)

    compiling = activity({"phase": "compiling", "elapsed_seconds": 1, "at_ms": 5_000})
    assert (compiling.status, compiling.running_since_ms) == (JobStatus.STARTING, None)
    running = activity({"phase": "running", "elapsed_seconds": 2, "at_ms": 6_000})
    assert (running.status, running.running_since_ms, running.progress) == (JobStatus.RUNNING, 6_000, None)
    counted = activity(
        {"phase": "running", "elapsed_seconds": 2, "at_ms": 6_000},
        {"fraction": 0.5, "completed": 1, "total": 2, "remaining_seconds": 3.0, "metrics": {}},
    )
    assert counted.progress is not None and (counted.progress.fraction, counted.progress.remaining_seconds) == (0.5, 3.0)


def test_the_ladder_reads_a_trains_progress_in_updates_as_the_one_record(tmp_path):
    import json

    from feedbax.contracts.jobs import JobProgress
    from feedbax.host import ladder
    from feedbax.host.store import Store

    path = tmp_path / "host.sqlite"
    old = json.dumps({"completed_updates": 3, "total_updates": 12, "metrics": {"loss": 1.0}})
    store = Store(path)
    store.db.execute("ALTER TABLE jobs ADD COLUMN request TEXT")
    store.db.execute(
        "INSERT INTO jobs (id, project, request, launch, slot, data, state, progress) VALUES (?,?,?,?,?,?,?,?)",
        ("stopped", "project", "train:request", "{}", "compute", "{}", "stopped", old),
    )
    store.db.execute(
        "INSERT INTO events (job, project, kind, data, time) VALUES (?,?,?,?,?)", ("stopped", "project", "progress", old, 0),
    )
    store.db.commit()
    with store.db:
        ladder.STEPS[0](store.db)
    (progress,) = store.db.execute("SELECT progress FROM jobs").fetchone()
    (event,) = store.db.execute("SELECT data FROM events").fetchone()
    for record in (json.loads(progress), json.loads(event)):
        assert JobProgress.model_validate({name: record[name] for name in JobProgress.model_fields if name in record}) \
            == JobProgress(fraction=0.25, completed=3, total=12)
        assert record["metrics"] == {"loss": 1.0} and "completed_updates" not in record
