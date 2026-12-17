import threading
import time

import pytest

from tests.support.host import wait_until


def _dies(error: BaseException) -> threading.Thread:
    def run():
        raise error

    thread = threading.Thread(target=run, name="dies")
    thread.start()
    return thread


def test_a_thread_dying_during_a_wait_ends_the_wait_with_its_traceback():
    started = time.monotonic()
    thread = _dies(KeyError("missing-reader-key"))
    with pytest.raises(AssertionError, match="missing-reader-key") as failure:
        wait_until(lambda: False)
    thread.join()
    assert "in run" in str(failure.value)
    assert time.monotonic() - started < 10


@pytest.mark.thread_raises(error=KeyError)
def test_a_thread_that_raises_as_declared_is_no_failure():
    _dies(KeyError("expected")).join()
    wait_until(lambda: True)
