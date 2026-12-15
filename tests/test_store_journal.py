"""The Store's journal names every ref, object and damage record that a writer changes."""

import os
from pathlib import Path
from queue import Queue
import threading

from feedbax.persistence.liveness import Days
from feedbax.feeds import Changed, Cursor, ReadAgain
from feedbax.persistence import artifact_custody, store_journal
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.retirement import Released, Selection, apply_retirement, plan_release, plan_retirement, select_attempts
from feedbax.persistence.store_damage import clear_damage, record_damage
from tests.support.hang import HANG_SECONDS
from tests.support.published_dataset import gain_dataset, not_kept_dataset, published_dataset


def _files(store: ImmutableArtifactBlobProvider) -> dict[str, bytes]:
    """Each file a reader can hold, under the name the journal gives it."""
    found: dict[str, bytes] = {}
    for family, folder in (("refs", "refs"), ("integrity", "integrity"), ("objects", "artifacts")):
        for directory, _, names in os.walk(store.root / folder):
            for name in names:
                if not name.startswith("."):
                    path = Path(directory, name)
                    relative = path.relative_to(store.root / folder).parts
                    found[f"{family}/{'/'.join(relative) if family == 'refs' else relative[-1]}"] = path.read_bytes()
    return found


def _journaled(store: ImmutableArtifactBlobProvider, operation) -> None:
    """Run ``operation`` and require that every ref and integrity record it created, changed or
    removed, and every object it changed or removed, is named in the journal after the cursor taken before it."""
    before = _files(store)
    cursor = store.changes(None).cursor
    operation()
    after = _files(store)
    moved = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    moved -= {name for name in moved if name.startswith("objects/") and name not in before}
    answer = store.changes(cursor)
    assert isinstance(answer, Changed) and moved <= answer.names, moved - answer.names
    assert moved, "the operation changed nothing"


def test_every_writer_names_what_it_changes_before_it_writes(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    request = published_dataset(store, "linearisation", "first").receipt.request.id

    _journaled(store, lambda: published_dataset(store, "another", "other"))
    _journaled(store, lambda: published_dataset(store, "linearisation", "rerun", gain=2.0))
    not_kept = not_kept_dataset(store, "gain", "gain")
    publish_dataset(store, gain_dataset(3.0))
    _journaled(store, lambda: SuccessView(store).keep(not_kept.ref, {"output"}))
    damaged = store.store_object(b"damaged")
    _journaled(store, lambda: record_damage(store, damaged, ValueError("changed"), verifier="test"))
    _journaled(store, lambda: clear_damage(store, damaged.sha256))
    path = store.object_path(damaged)
    path.chmod(0o644)
    path.write_bytes(b"corrupt!")
    _journaled(store, lambda: store.store_object(b"damaged"))

    selection = Selection(selectors=("test",), attempts=(), releases={request: Released("output", frozenset({"output"}))})
    released = plan_release(store, selection)
    _journaled(store, lambda: apply_retirement(released, released.plan.id, reason="test", source="test", keep_removed=Days(14)))
    planned = plan_retirement(store, select_attempts(store, attempts=["first", "other", "rerun", "gain"], selectors=("test",)))
    _journaled(store, lambda: apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14)))


def test_a_reader_that_sees_a_new_name_waits_for_the_ref_it_names(tmp_path, monkeypatch):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    store.compare_and_swap_ref("seed", expected=None, replacement={"n": 1})
    cursor = store.changes(None).cursor
    events: Queue[str] = Queue()
    release = threading.Event()
    write = artifact_custody.write_store_metadata
    lock = artifact_custody._shared_store_lock

    def paused(root, path, data, **options):
        if "refs" in path.parts:
            events.put("appended")
            assert release.wait(HANG_SECONDS)
        write(root, path, data, **options)

    def waiting(root):
        events.put("waiting")
        return lock(root)

    monkeypatch.setattr(artifact_custody, "write_store_metadata", paused)
    monkeypatch.setattr(artifact_custody, "_shared_store_lock", waiting)
    writer = threading.Thread(
        target=lambda: store.compare_and_swap_ref("held", expected=None, replacement={"n": 2}),
    )
    writer.start()
    assert events.get(timeout=HANG_SECONDS) == "appended"
    seen: list[tuple[frozenset[str], dict | None]] = []

    def read() -> None:
        answer = store.changes(cursor)
        seen.append((answer.names, store.read_ref("held")))
        events.put("returned")

    reader = threading.Thread(target=read)
    reader.start()
    assert events.get(timeout=HANG_SECONDS) == "waiting"
    release.set()
    writer.join()
    reader.join()
    assert seen == [(frozenset({"refs/held"}), {"n": 2})]


def test_a_cursor_the_journal_cannot_answer_from_gets_a_read_again(tmp_path, monkeypatch):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    assert store.changes(Cursor("", 0)) == Changed(frozenset(), Cursor("", 0))
    store.compare_and_swap_ref("a", expected=None, replacement={"n": 1})
    assert isinstance(store.changes(Cursor("", 0)), ReadAgain)
    old = store.changes(None).cursor

    monkeypatch.setattr(store_journal, "_LIMIT", 1)
    store.compare_and_swap_ref("b", expected=None, replacement={"n": 1})
    store.compare_and_swap_ref("c", expected=None, replacement={"n": 1})
    answer = store.changes(old)
    assert isinstance(answer, ReadAgain) and answer.cursor.instance != old.instance
    assert store.changes(None).cursor == answer.cursor

    monkeypatch.setattr(store_journal, "_LIMIT", 4 * 1024 * 1024)
    journal = store.root / store_journal.JOURNAL
    with journal.open("ab") as stream:
        stream.write(b"refs/to")
    store.compare_and_swap_ref("d", expected=None, replacement={"n": 1})
    after = store.changes(answer.cursor)
    assert after == Changed(frozenset({"refs/to", "refs/d"}), after.cursor)
