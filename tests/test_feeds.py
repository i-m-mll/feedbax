"""The feed contract of ``feedbax.feeds``, held by property against a model of what was appended."""

from __future__ import annotations

from threading import Event, Thread
from time import monotonic

from hypothesis import given, strategies as st

from feedbax.feeds import Changed, Cursor, Follower, Journal, ReadAgain

NAMES = ("a", "b", "c", "d")

appends = st.tuples(
    st.just("append"), st.sets(st.sampled_from(NAMES)), st.dictionaries(st.sampled_from(NAMES), st.integers(), max_size=2),
)
asks = st.tuples(
    st.just("ask"),
    st.sampled_from(("seen", "other_instance", "ahead", "none")),
    st.integers(min_value=0, max_value=10**6),
)


@given(capacity=st.integers(min_value=0, max_value=6), ops=st.lists(st.one_of(appends, asks), max_size=40))
def test_changes_names_everything_after_a_cursor_or_reads_again(capacity, ops):
    journal = Journal("one", capacity)
    model: list[tuple[frozenset[str], dict[str, int]]] = []
    seen = [journal.cursor]
    for op in ops:
        if op[0] == "append":
            _, names, values = op
            seen.append(journal.append(names, values))
            model.append((frozenset(names) | values.keys(), values))
            continue
        _, kind, pick = op
        head = len(model)
        after = {
            "seen": lambda: seen[pick % len(seen)],
            "other_instance": lambda: Cursor("two", min(pick, head)),
            "ahead": lambda: Cursor("one", head + 1 + pick),
            "none": lambda: None,
        }[kind]()
        answer = journal.changes(after, 0)
        assert answer.cursor == Cursor("one", head)
        retained = after is not None and after.instance == "one" and head - capacity <= after.position <= head
        assert isinstance(answer, Changed) == retained
        if not isinstance(answer, Changed):
            continue
        later = model[after.position:]
        assert answer.names >= frozenset().union(*(names for names, _ in later))
        for name, value in answer.values.items():
            last = next(entry for entry in reversed(later) if name in entry[0])
            assert last[1].get(name) == value and name in last[1]


def test_a_waiting_call_returns_on_an_append():
    journal = Journal("one", 4)
    ready = Event()
    answers = []

    def ask():
        ready.set()
        answers.append(journal.changes(journal.cursor, 30))

    thread = Thread(target=ask)
    thread.start()
    ready.wait()
    started = monotonic()
    journal.append({"a"})
    thread.join(timeout=10)
    assert not thread.is_alive() and monotonic() - started < 10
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
        assert arrived.wait(10)
        assert told == [ReadAgain(Cursor("one", 0))]
        arrived.clear()
        journal.append({"a"}, {"a": 1})
        assert arrived.wait(10)
    assert told[1] == Changed(frozenset({"a"}), Cursor("one", 1), {"a": 1})
    assert failures[1] - failures[0] >= 0.02
