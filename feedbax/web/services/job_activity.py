"""Studio's held view of host jobs, kept current by one follower of the host event stream."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
import logging
from threading import Condition, Thread

from feedbax.contracts.refusal import JobActivityStopped, Refused
from feedbax.contracts.jobs import (
    StudioActivityJob,
    StudioCursor,
    StudioEarlierJobs,
    StudioJobSnapshot,
    StudioLocalSession,
    StudioRunEvents,
)
from feedbax.feeds import Answer, Changed, Cursor, Follower, Journal, ReadAgain
from feedbax.host import HostDefect
from feedbax.jobs import (
    ActivityEntry,
    ActivityPage,
    HostRows,
    InvalidJobRecord,
    JobService,
)
from feedbax.keeping import wait_until_quiet
from feedbax.phases import waiting

_log = logging.getLogger(__name__)

_FOLLOW_WAIT = 5.0
# While the host is unreachable, probe it from this delay, doubling to the limit, so reads recover soon after it answers.
_PROBE_DELAY = 0.05
_PROBE_LIMIT = 1.0
_EARLIER_AT_ONCE = 64
"""How many of the earlier rows one append carries: each is drawn once by every window."""


@dataclass(frozen=True, slots=True)
class HostEvent:
    """A Host event as the backend's journal holds it: the Host cursor of its page, and the event with its row."""

    host: Cursor
    entry: ActivityEntry


@dataclass(frozen=True, slots=True)
class EarlierRows:
    """Ended, seen jobs as the backend's journal holds them: rows read since the last such append, in the order a
    snapshot lists them, and how many of each project are still to come."""

    rows: tuple[StudioActivityJob | InvalidJobRecord, ...]
    left: Mapping[str, int]

    def sent(self, projects: Collection[str] | None) -> StudioEarlierJobs:
        """What a stream of ``projects``, or of every project, sends of it."""
        rows = [row for row in self.rows if projects is None or _project_of(row) in projects]
        return StudioEarlierJobs(
            jobs=[row for row in rows if isinstance(row, StudioActivityJob)],
            unreadable=[row.unreadable() for row in rows if isinstance(row, InvalidJobRecord)],
            earlier=sum(count for project, count in self.left.items() if projects is None or project in projects),
        )


class _Earlier:
    """The rest of one read of every row: the ended, seen jobs whose rows are still to be read, newest first, and the
    rows read of them. A job with news leaves both, as its event carries its row."""

    def __init__(self, held: HostRows) -> None:
        self.held = held
        projects = held.projects
        self.pending = {job_id: projects[job_id] for job_id in reversed(projects)}
        self.rows: dict[str, StudioActivityJob | InvalidJobRecord] = {}
        self.told = len(self.pending)
        """How many the journal, or the snapshot before any append, last said are to come."""
        self.failed: set[str] = set()
        """The jobs whose last read failed; their rows are unreadable records."""

    def drop(self, job_id: str) -> None:
        self.pending.pop(job_id, None)
        self.rows.pop(job_id, None)
        self.failed.discard(job_id)

    def retry(self) -> None:
        """Await again the jobs whose read failed."""
        for job_id in self.failed:
            self.pending[job_id] = _project_of(self.rows.pop(job_id))
        self.failed.clear()
        self.told = len(self.pending)

    def take(self, read: Mapping[str, StudioActivityJob | InvalidJobRecord]) -> EarlierRows:
        """Hold the rows ``read`` that are still awaited."""
        taken = {job_id: row for job_id, row in read.items() if self.pending.pop(job_id, None) is not None}
        self.rows |= taken
        self.told = len(self.pending)
        return EarlierRows(tuple(reversed(taken.values())), Counter(self.pending.values()))


def studio_cursor(cursor: Cursor) -> StudioCursor:
    return StudioCursor(instance=cursor.instance, position=cursor.position)


def _project_of(row: StudioActivityJob | InvalidJobRecord) -> str:
    return row.project if isinstance(row, InvalidJobRecord) else row.project_id


class JobActivity:
    """Answer job reads from state learned from the host's events, never from a read-time host call.

    One `Follower` follows the host's events. Each page is applied to the held Activity rows, and then each of its
    events is appended to the backend's journal as one change of its job, so a snapshot read after a journal cursor
    holds every event up to it. When the host cannot say what changed since the held cursor (its database was
    replaced), or applying a page failed, every row is read again and the journal forgets, so every window reads again.

    A read of every row reads the results of the jobs that have not ended and of the ended ones not yet seen, and a
    snapshot waits for those alone. A thread then reads the rest, a row at a time while nothing is being answered, and
    appends them to the journal some at a time. Those whose read failed are read again after the next snapshot.
    """

    def __init__(self, service: JobService, journal: Journal) -> None:
        self._service = service
        self._journal = journal
        self._changed = Condition()
        self._follower: Follower | None = None
        self._subscription = ExitStack()
        self._stopped = False
        self._loaded = False
        self._held = False
        self._error: Exception | None = None
        self._rows: dict[str, StudioActivityJob | InvalidJobRecord] = {}
        self._cursor = Cursor("", 0)
        self._earlier: _Earlier | None = None
        self._reader: Thread | None = None
        """The thread that reads the earlier rows, while any are awaited."""

    def snapshot(self, *, project: str | None = None) -> StudioJobSnapshot:
        with self._changed:
            self._await_loaded()
            cursor = self._journal.cursor
            if self._earlier is not None and self._earlier.failed:
                self._earlier.retry()
                self._read_awaited()
            held, awaited = (self._earlier.rows, self._earlier.pending) if self._earlier is not None else ({}, {})
            rows = [
                row for row in (*reversed(held.values()), *self._rows.values())
                if project is None or _project_of(row) == project
            ]
            return StudioJobSnapshot(
                jobs=[row for row in rows if isinstance(row, StudioActivityJob)],
                unreadable=[row.unreadable() for row in rows if isinstance(row, InvalidJobRecord)],
                cursor=studio_cursor(cursor),
                earlier=sum(project is None or of == project for of in awaited.values()),
                sessions=[StudioLocalSession()],
            )

    def run_events(self, job_id: str) -> StudioRunEvents:
        """One run's events, read from the host after the journal's cursor is taken."""
        cursor = self._journal.cursor
        return StudioRunEvents(cursor=studio_cursor(cursor), events=self._service.run_events(job_id))

    def advance(self) -> None:
        """Return once the follower has applied every event the host holds now, so this server's own writes are
        visible to its next read."""
        with self._changed:
            if not self._loaded:
                return
        try:
            head = self._service.activity_page(after=None, wait=0).cursor
        except (Refused, HostDefect) as error:
            self._fail(error)
            return
        with self._changed:
            while (
                self._loaded and self._error is None and not self._stopped
                and self._cursor.instance == head.instance and self._cursor.position < head.position
            ):
                with waiting("the Host's jobs"):
                    self._changed.wait()

    def put(self, job: StudioActivityJob) -> None:
        with self._changed:
            for rows in (self._rows, self._earlier.rows if self._earlier is not None else {}):
                if job.job_id in rows:
                    rows[job.job_id] = job

    def close(self) -> None:
        """Stop following and return once the follower has made its last host call, and the last earlier row is read."""
        with self._changed:
            self._stopped = True
            follower = self._follower
            self._changed.notify_all()
        if follower is not None:
            follower.close()
        if (reader := self._reader) is not None:
            reader.join()
        self._subscription.close()

    @property
    def journal(self) -> Journal:
        return self._journal

    def following(self) -> bool:
        """Whether every host event since a read of every row is in the journal, so that a reader that begins now
        hears of each later one there. Asking starts nothing: a window's first read of its jobs starts following."""
        with self._changed:
            return self._loaded and self._error is None and not self._stopped

    def _await_loaded(self) -> None:
        if self._stopped:
            raise Refused(JobActivityStopped())
        if self._follower is None:
            self._follower = Follower(
                self._changes, None, wait=_FOLLOW_WAIT, retry_delay=_PROBE_DELAY, retry_limit=_PROBE_LIMIT,
                name="studio-job-activity",
            )
            self._subscription.enter_context(self._follower.subscribed(self._told))
            self._follower.start()
        with waiting("the Host's jobs"):
            while not self._loaded and self._error is None and not self._stopped:
                self._changed.wait()
        if self._stopped:
            raise Refused(JobActivityStopped())
        if isinstance(self._error, Refused):
            raise self._error
        if self._error is not None:
            raise Refused(JobActivityStopped()) from self._error

    def _changes(self, after: Cursor | None, wait: float) -> Changed:
        """The host's events after ``after`` as a change of their requests, each carrying the page; or, when nothing
        is held or the host cannot say what changed, a read of every row, from whose cursor the follower continues."""
        try:
            with self._changed:
                loaded, failing = self._loaded, self._error is not None
            if loaded:
                # A held error answers every read, so after one the next page is a probe that returns at once.
                page = self._service.activity_page(after=after, wait=0 if failing else wait)
                if not isinstance(page, ReadAgain):
                    with self._changed:
                        self._error = None
                        self._changed.notify_all()
                    return Changed(page.requests, page.cursor, {request: page for request in page.requests})
            return Changed(frozenset(), self._load())
        except Exception as error:
            self._fail(error)
            raise

    def _told(self, answer: Answer) -> None:
        assert isinstance(answer, Changed)
        try:
            self._apply(next(iter(answer.values.values())))
        except Exception as error:
            with self._changed:
                self._loaded = False
            self._fail(error)

    def _fail(self, error: Exception) -> None:
        with self._changed:
            self._error = error
            self._changed.notify_all()

    def _load(self) -> Cursor:
        snapshot = self._service.activity_snapshot()
        with self._changed:
            self._rows = {row.job_id: row for row in snapshot.rows}
            self._cursor = snapshot.cursor
            self._earlier = _Earlier(snapshot.earlier)
            if self._held:
                # Rows are replaced first, so that a snapshot whose cursor survives this holds them.
                self._journal.forget()
            self._held = True
            self._loaded = True
            self._error = None
            self._changed.notify_all()
            self._read_awaited()
        return snapshot.cursor

    def _read_awaited(self) -> None:
        """Start reading the awaited rows, unless they are being read; under the lock."""
        if self._earlier is not None and self._earlier.pending and self._reader is None and not self._stopped:
            self._reader = Thread(target=self._read_earlier, name="studio-earlier-jobs", daemon=True)
            self._reader.start()

    def _read_earlier(self) -> None:
        """Read the awaited rows, newest first, each once nothing is being answered, and append them as they come. A
        read of every row meanwhile replaces what is awaited. A job whose read fails is appended as unreadable, and
        is read again at the next snapshot."""
        while True:
            with self._changed:
                earlier = self._earlier
                assert earlier is not None
                if self._stopped or not earlier.pending:
                    if earlier.told and not self._stopped:
                        # News of the last awaited jobs left none to read; the windows still count them.
                        self._append_earlier(earlier, {})
                    self._reader = None
                    return
                batch = list(islice(earlier.pending, _EARLIER_AT_ONCE))
            read: dict[str, StudioActivityJob | InvalidJobRecord] = {}
            failed: dict[str, Exception] = {}
            rows = None
            for position, job_id in enumerate(batch):
                try:
                    wait_until_quiet(lambda: True)
                    if self._stopped:
                        break
                    if rows is None:
                        rows = earlier.held.read(batch[position:])
                    _, read[job_id] = next(rows)
                except Exception as error:
                    # A generator that raised is spent; the jobs after this one are read by another.
                    rows = None
                    failed[job_id] = error
                    read[job_id] = earlier.held.invalid(job_id, error)
            if failed:
                _log.error(
                    "%d of the earlier jobs could not be read, the first of them %s", len(failed), next(iter(failed)),
                    exc_info=next(iter(failed.values())),
                )
            with self._changed:
                if self._earlier is earlier:
                    earlier.failed.update(failed.keys() & earlier.pending.keys())
                    self._append_earlier(earlier, read)

    def _append_earlier(self, earlier: _Earlier, read: Mapping[str, StudioActivityJob | InvalidJobRecord]) -> None:
        """Hold and append the rows ``read``, under the lock, so that a snapshot's cursor says which it holds."""
        self._journal.append((), {"jobs:earlier": earlier.take(read)})

    def _apply(self, page: ActivityPage) -> None:
        with self._changed:
            # Rows are kept in the order of their latest change, so Activity can order projects by recency.
            for entry in page.entries:
                if entry.activity is not None:
                    if self._earlier is not None:
                        self._earlier.drop(entry.activity.job_id)
                    self._rows.pop(entry.activity.job_id, None)
                    self._rows[entry.activity.job_id] = entry.activity
            self._cursor = page.cursor
            self._changed.notify_all()
        for entry in page.entries:
            name = f"job:{entry.event['job_id']}"
            self._journal.append((name,), {name: HostEvent(page.cursor, entry)})
