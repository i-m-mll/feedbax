"""The check that a test leaves no reader waits for what holds one only until it finishes."""

import gc
import threading

import pytest

from feedbax.feeds import Changed, Follower
from feedbax.file_feed import process_files
from feedbax.project_folder import ProjectFolder, SavedPlanMemo
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries
from tests.support.hang import HANG_SECONDS
from tests.support.host import let_go
from tests.support.managed_train_fixture import managed_train_project
from tests.support.saved_project import save_project


class _Hold:
    """Holds a thread at a place in its work until the check waits for it."""

    def __init__(self) -> None:
        self.reached, self.awaited = threading.Event(), threading.Event()

    def here(self) -> None:
        self.reached.set()
        assert self.awaited.wait(HANG_SECONDS)

    def waited_by(self, call):
        def waits(*args, **kwargs):
            self.awaited.set()
            return call(*args, **kwargs)
        return waits


def _compiling(hold, monkeypatch):
    """A compile's thread at work after its last answer."""
    completed = SavedPlanMemo._completed

    def held(memo, session, plan):
        completed(memo, session, plan)
        hold.here()

    monkeypatch.setattr(SavedPlanMemo, "_completed", held)
    yield
    monkeypatch.setattr(threading.Thread, "join", hold.waited_by(threading.Thread.join))
    yield


def _telling(hold, monkeypatch):
    """The file source's follower telling the service of a change."""
    changed = ProjectFolder._files_changed

    def held(folders, answer):
        changed(folders, answer)
        if isinstance(answer, Changed) and "late" in answer.names:
            hold.here()

    monkeypatch.setattr(ProjectFolder, "_files_changed", held)
    yield
    monkeypatch.setattr(Follower, "delivered", hold.waited_by(Follower.delivered))
    process_files()[0].journal.append(["late"])
    yield


def _collecting(hold, monkeypatch):
    """Another thread inside a collection, which a finalizer holds; it is let go once the check has tried its own."""
    collect = gc.collect

    class Cycle:
        def __init__(self):
            self.itself = self

        def __del__(self):
            hold.here()

    def collecting():
        Cycle()
        while not hold.reached.is_set():
            collect()

    def tried():
        found = collect()
        hold.awaited.set()
        return found

    yield
    threading.Thread(target=collecting, daemon=True).start()
    assert hold.reached.wait(HANG_SECONDS)
    monkeypatch.setattr(gc, "collect", tried)
    yield


@pytest.mark.parametrize("holder", [_compiling, _telling, _collecting])
def test_a_reader_is_let_go_once_what_is_finishing_with_it_has_finished(holder, tmp_path, monkeypatch):
    """Caught: a test that dropped its folder service fails now and then, as the check collected while the compile's
    thread was still at work after its answer, the file source's follower was still telling the service of a change, or
    another thread was collecting."""
    files, _ = process_files()
    before = files.watches()
    hold = _Hold()
    holding = holder(hold, monkeypatch)
    next(holding)
    try:
        folders = ProjectFolderService(tmp_path, application_registries())
        save_project(folders.root / "held", managed_train_project())
        folders.read_plan("held", revision=None)
        next(holding)
        assert hold.reached.wait(HANG_SECONDS)
        del folders
        assert files.watches() - before
        let_go()
        assert not files.watches() - before
    finally:
        hold.awaited.set()
