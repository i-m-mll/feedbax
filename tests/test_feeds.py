"""The feed contract of ``feedbax.feeds``, held by property against a model of what was appended."""

from __future__ import annotations

from threading import Event, Thread
from time import monotonic

from hypothesis import given, strategies as st

from feedbax.feeds import Appended, Changed, Cursor, Follower, Journal, ReadAgain
from tests.support.hang import HANG_SECONDS

NAMES = ("a", "b", "c", "d")

appends = st.tuples(
    st.just("append"), st.sets(st.sampled_from(NAMES)), st.dictionaries(st.sampled_from(NAMES), st.integers(), max_size=2),
)
forgets = st.tuples(st.just("forget"))
asks = st.tuples(
    st.just("ask"),
    st.sampled_from(("seen", "other_instance", "ahead", "none")),
    st.integers(min_value=0, max_value=10**6),
)


@given(
    capacity=st.integers(min_value=0, max_value=6),
    ops=st.lists(st.one_of(appends, asks, forgets), max_size=40),
)
def test_changes_and_appends_follow_what_was_appended_or_read_again(capacity, ops):
    """Caught: a name appended after a cursor is missing from ``changes``, an append is missing or out of order in
    ``appends``, a value is not its name's latest, or a cursor the journal cannot answer from (another instance, ahead,
    older than what it keeps, or given out before ``forget``) is not answered ``ReadAgain``."""
    journal = Journal("one", capacity)
    model: list[tuple[frozenset[str], dict[str, int]] | None] = []
    forgotten = 0
    seen = [journal.cursor]
    for op in ops:
        if op[0] == "append":
            _, names, values = op
            seen.append(journal.append(names, values))
            model.append((frozenset(names) | values.keys(), values))
            continue
        if op[0] == "forget":
            journal.forget()
            model.append(None)
            forgotten = len(model)
            continue
        _, kind, pick = op
        head = len(model)
        match kind:
            case "seen":
                after = seen[pick % len(seen)]
            case "other_instance":
                after = Cursor("two", min(pick, head))
            case "ahead":
                after = Cursor("one", head + 1 + pick)
            case "none":
                after = None
        answer = journal.changes(after, 0)
        appended = journal.appends(after, 0)
        assert answer.cursor == appended.cursor == Cursor("one", head)
        floor = max(forgotten, head - capacity)
        retained = after is not None and after.instance == "one" and floor <= after.position <= head
        assert isinstance(answer, Changed) == retained == isinstance(appended, Appended)
        if not isinstance(answer, Changed):
            continue
        later = model[after.position:]
        assert all(entry is not None for entry in later)
        assert answer.names >= frozenset().union(*(names for names, _ in later))
        for name, value in answer.values.items():
            last = next(entry for entry in reversed(later) if name in entry[0])
            assert last[1].get(name) == value and name in last[1]
        assert [(append.cursor.position, append.names, dict(append.values)) for append in appended.appends] == [
            (after.position + offset + 1, names, values) for offset, (names, values) in enumerate(later)
        ]


def test_a_waiting_call_returns_on_an_append():
    journal = Journal("one", 4)
    ready = Event()
    answers = []

    def ask():
        after = journal.cursor
        ready.set()
        answers.append(journal.changes(after, 2 * HANG_SECONDS))

    thread = Thread(target=ask, daemon=True)
    thread.start()
    ready.wait()
    journal.append({"a"})
    thread.join(timeout=HANG_SECONDS)
    assert not thread.is_alive()
    assert answers == [Changed(frozenset({"a"}), Cursor("one", 1))]


def test_a_call_with_nothing_changed_returns_no_names_at_the_head():
    journal = Journal("one", 4)
    journal.append({"a"})
    assert journal.changes(journal.cursor, 0.01) == Changed(frozenset(), Cursor("one", 1))


def test_a_subscriber_is_called_on_each_append_while_entered():
    journal = Journal("one", 4)
    called = []
    with journal.subscribed(lambda: called.append(journal.cursor.position)):
        journal.append({"a"})
        journal.append({"b"})
    journal.append({"c"})
    assert called == [1, 2]


def test_a_follower_tells_names_and_continues_from_a_read_again_after_the_source_fails():
    journal = Journal("one", 4)
    stale = Cursor("gone", 7)
    failures = []

    def source(after, wait):
        if len(failures) < 2:
            failures.append(monotonic())
            raise OSError("the source is unreachable")
        return journal.changes(after, wait)

    told = []
    arrived = Event()

    def tell(answer):
        told.append(answer)
        arrived.set()

    follower = Follower(source, stale, wait=0.05, retry_delay=0.02)
    with follower.subscribed(tell), follower:
        assert arrived.wait(HANG_SECONDS)
        assert told == [ReadAgain(Cursor("one", 0))]
        arrived.clear()
        journal.append({"a"}, {"a": 1})
        assert arrived.wait(HANG_SECONDS)
    assert told[1] == Changed(frozenset({"a"}), Cursor("one", 1), {"a": 1})
    assert failures[1] - failures[0] >= 0.02
