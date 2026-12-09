"""A job record from before JobProgress has no progress, not a refusal."""

from feedbax.jobs import _job_progress


def test_progress_from_before_job_progress_is_none():
    """Caught: one old session's snapshot made every remote-session observation pass raise."""
    assert _job_progress({"progress": {"elapsed_seconds": 523.9, "metrics": {"grad_norm": 1.0}}}) is None


def test_current_progress_is_kept():
    progress = _job_progress({"progress": {"fraction": 0.5, "completed": 5, "total": 10, "metrics": {}}})
    assert (progress.fraction, progress.completed, progress.total) == (0.5, 5, 10)
