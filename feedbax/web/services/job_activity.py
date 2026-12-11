"""Studio's held view of host jobs, kept current by one follower of the host event stream."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from threading import Condition

from feedbax.contracts.refusal import JobActivityStopped, Refused
from feedbax.contracts.jobs import (
    StudioActivityJob,
    StudioCursor,
    StudioJobSnapshot,
    StudioLocalSession,
    StudioRunEvents,
)
from feedbax.feeds import Answer, Changed, Cursor, Follower, Journal, ReadAgain
from feedbax.host import HostDefect
from feedbax.jobs import (
    ActivityEntry,
    ActivityPage,
    ActivitySnapshot,
    InvalidJobRecord,
    JobService,
)

_FOLLOW_WAIT = 5.0
# While the host is unreachable, probe it from this delay, doubling to the limit, so reads recover soon after it answers.
_PROBE_DELAY = 0.05
_PROBE_LIMIT = 1.0


@dataclass(frozen=True, slots=True)
class HostEvent:
    """A Host event as the backend's journal holds it: the Host cursor of its page, and the event with its row."""

    host: Cursor
    entry: ActivityEntry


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

    def snapshot(self, *, project: str | None = None) -> StudioJobSnapshot:
        with self._changed:
            self._await_loaded()
            cursor = self._journal.cursor
            rows = [row for row in self._rows.values() if project is None or _project_of(row) == project]
            return StudioJobSnapshot(
                jobs=[row for row in rows if isinstance(row, StudioActivityJob)],
                unreadable=[row.unreadable() for row in rows if isinstance(row, InvalidJobRecord)],
                cursor=studio_cursor(cursor),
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
                self._changed.wait()

    def put(self, job: StudioActivityJob) -> None:
        with self._changed:
            if job.job_id in self._rows:
                self._rows[job.job_id] = job

    def close(self) -> None:
        """Stop following and return once the follower has made its last host call."""
        with self._changed:
            self._stopped = True
            follower = self._follower
            self._changed.notify_all()
        if follower is not None:
            follower.close()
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
            if self._held:
                # Rows are replaced first, so that a snapshot whose cursor survives this holds them.
                self._journal.forget()
            self._held = True
            self._loaded = True
            self._error = None
            self._changed.notify_all()
        return snapshot.cursor

    def _apply(self, page: ActivityPage) -> None:
        with self._changed:
            known = self._rows.keys()
            admitted = {
                _project_of(entry.activity) for entry in page.entries
                if entry.activity is not None and entry.activity.job_id not in known
            }
        refreshed: list[ActivitySnapshot] = [
            self._service.activity_snapshot(project=project) for project in sorted(admitted)
        ]
        with self._changed:
            # Rows are kept in the order of their latest change, so Activity can order projects by recency.
            for entry in page.entries:
                if entry.activity is not None:
                    self._rows.pop(entry.activity.job_id, None)
                    self._rows[entry.activity.job_id] = entry.activity
            for snapshot in refreshed:
                self._rows.update((row.job_id, row) for row in snapshot.rows)
            self._cursor = page.cursor
            self._changed.notify_all()
        for entry in page.entries:
            name = f"job:{entry.event['job_id']}"
            self._journal.append((name,), {name: HostEvent(page.cursor, entry)})
