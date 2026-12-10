"""Start a test's Store reads as new processes start them, with nothing hashed or decoded before."""

import threading

import pytest

from feedbax.persistence import artifact_custody


class _ByProcess:
    """One memo for the threads of an `inline_host`, which stand for the Host's process, and one for the rest."""

    def __init__(self, new) -> None:
        self._host, self._client = new(), new()

    def __getattr__(self, name: str):
        inline = threading.current_thread().name.startswith("inline-")
        return getattr(self._host if inline else self._client, name)


def forget_read_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty the memos of hashed objects and decoded values for the rest of the test, one for each process an
    `inline_host` test stands for."""
    monkeypatch.setattr(artifact_custody, "_verified", _ByProcess(artifact_custody._VerifiedObjects))
    monkeypatch.setattr(artifact_custody, "_decoded", _ByProcess(artifact_custody._Decoded))
