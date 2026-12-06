"""A pytest process runs only the audit hooks Feedbax needs, since each one runs on every audited event."""

from tests.support.audit_hooks import ADDED

# The worker recorder observes the files a job opens while it monitors a delivery.
ALLOWED = {"feedbax.validity.recording._observe_open"}


# Catches: a dependency upgrade (filelock from 3.30 adds one at import) or a test module adding a hook at import,
# which every later test in the process then pays for on every `open`, `compile` and `id`.
def test_the_process_adds_only_allowed_audit_hooks() -> None:
    assert set(ADDED) <= ALLOWED
