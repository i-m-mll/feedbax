"""A thread that ends by an unhandled exception fails the test during which it died.

`threading.excepthook` records the exception. A `wait_until` that is waiting stops and fails with the thread's
traceback (`raise_if_thread_died`); a test that does not wait fails at its teardown. A test that expects a thread
to raise says so with `@pytest.mark.thread_raises(error=ErrorType)` (or a tuple of types); a thread that ends by one of those types
is not a failure, and the test fails at teardown if none did.

Only threads of the pytest process are seen; each xdist worker is a process with its own hook. Pytest's own
thread-exception warning is switched off (`-p no:threadexception` in `addopts`), since it would replace this hook
around each test phase and only warn.

Loaded as a plugin by `tests/conftest.py`.
"""

from collections.abc import Iterator
import threading
import traceback

import pytest

_original_hook = threading.excepthook
_died: list[str] = []
_expected: tuple[type[BaseException], ...] = ()
_expected_seen = False


def _record(args: threading.ExceptHookArgs) -> None:
    global _expected_seen
    if args.exc_type is SystemExit:
        return
    if issubclass(args.exc_type, _expected):
        _expected_seen = True
        return
    name = args.thread.name if args.thread is not None else "<unknown>"
    report = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    _died.append(f"Thread {name!r} ended by an unhandled exception:\n{report}")
    _original_hook(args)


def _as_tuple(error: type[BaseException] | tuple[type[BaseException], ...]) -> tuple[type[BaseException], ...]:
    return error if isinstance(error, tuple) else (error,)


def raise_if_thread_died() -> None:
    """Fail the current test with the traceback of a thread that has died during it."""
    if _died:
        report = "\n".join(_died)
        _died.clear()
        raise AssertionError(report)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "thread_raises(error): a test during which a thread ends by an exception of this type or tuple of types; "
        "the test fails if none does",
    )
    threading.excepthook = _record


def pytest_unconfigure() -> None:
    threading.excepthook = _original_hook


@pytest.fixture(autouse=True)
def _threads_do_not_die(request: pytest.FixtureRequest) -> Iterator[None]:
    global _expected, _expected_seen
    marker = request.node.get_closest_marker("thread_raises")
    _expected, _expected_seen = (_as_tuple(marker.kwargs["error"]) if marker else ()), False
    _died.clear()
    yield
    died, seen, expected = list(_died), _expected_seen, _expected
    _died.clear()
    _expected = ()
    if died:
        pytest.fail("\n".join(died), pytrace=False)
    if expected and not seen:
        pytest.fail(f"No thread ended by {' or '.join(error.__name__ for error in expected)}.")
