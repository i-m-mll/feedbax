"""Studio's held view of host jobs, kept current by one follower of the host event stream."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from threading import Condition

from feedbax.contracts.refusal import JobActivityStopped, Refused
from feedbax.contracts.jobs import (
    StudioActivityAfter,
    StudioActivityJob,
    StudioActivityRuns,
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
    ActivityRead,
    InvalidJobRecord,
    JobService,
    SEEN_ALL,
)
from feedbax.phases import waiting

_FOLLOW_WAIT = 5.0
# While the host is unreachable, probe it from this delay, doubling to the limit, so reads recover soon after it answers.
_PROBE_DELAY = 0.05
_PROBE_LIMIT = 1.0


@dataclass(frozen=True, slots=True)
class HostEvent:
    """A Host event as the backend's journal holds it: the Host cursor of its page, and the event with its row."""

    host: Cursor
    entry: ActivityEntry


def activity_after(after: tuple[int, int] | None) -> StudioActivityAfter | None:
    return StudioActivityAfter(ended_at_ms=after[0], position=after[1]) if after is not None else None


def activity_runs(read: ActivityRead) -> StudioActivityRuns:
    """A read of more ended runs as a window receives it."""
    return StudioActivityRuns(
        jobs=[row for row in read.rows if isinstance(row, StudioActivityJob)],
        unreadable=[row.unreadable() for row in read.rows if isinstance(row, InvalidJobRecord)],
        after=activity_after(read.after),
    )


def studio_cursor(cursor: Cursor) -> StudioCursor:
    return StudioCursor(instance=cursor.instance, position=cursor.position)


def _project_of(row: StudioActivityJob | InvalidJobRecord) -> str:
    return row.project if isinstance(row, InvalidJobRecord) else row.project_id


class JobActivity:
    """Answer job reads from what Activity lists, kept current by the host's events.

    One `Follower` follows the host's events. Each page is applied to the held rows, and then each of its events is
    appended to the backend's journal as one change of its job, so a snapshot read after a journal cursor holds every
    event up to it. When the host cannot say what changed since the held cursor (its database was replaced), or
    applying a page failed, the held rows are read again and the journal forgets, so every window reads again.

    The held rows are what a read of what Activity lists gave, of every project at first and of a project when a
    window of it first asks, and every job an event told of since. Each read is bounded by what it lists, so none
    grows with the Host's history; a window reads older ended runs from the Host when it shows them (`more`).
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
        self._read: dict[str | None, tuple[int, int] | None] = {}
        """The scopes read, every project's as ``None``, with where a read of more of each continues."""

    def snapshot(self, *, project: str | None = None) -> StudioJobSnapshot:
        with self._changed:
            self._await_loaded()
            if project not in self._read:
                self._hold(self._service.activity(project), project)
            cursor = self._journal.cursor
            rows = [row for row in self._rows.values() if project is None or _project_of(row) == project]
            return StudioJobSnapshot(
                jobs=[row for row in rows if isinstance(row, StudioActivityJob)],
                unreadable=[row.unreadable() for row in rows if isinstance(row, InvalidJobRecord)],
                cursor=studio_cursor(cursor),
                after=activity_after(self._read[project]),
                sessions=[StudioLocalSession()],
            )

    def more(self, *, project: str | None, after: StudioActivityAfter) -> StudioActivityRuns:
        """The ended runs not seen of ``project``, or of every project, older than ``after``, read from the Host."""
        return activity_runs(self._service.activity(project, after=(after.ended_at_ms, after.position)))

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
        read = self._service.activity(None)
        with self._changed:
            self._rows = {}
            self._read = {}
            self._hold(read, None)
            self._cursor = read.cursor
            if self._held:
                # Rows are replaced first, so that a snapshot whose cursor survives this holds them.
                self._journal.forget()
            self._held = True
            self._loaded = True
            self._error = None
            self._changed.notify_all()
        return read.cursor

    def _hold(self, read: ActivityRead, scope: str | None) -> None:
        """Hold the rows of ``read``, of ``scope``, that are not held; one held came from a later event. Under the
        lock."""
        for row in read.rows:
            self._rows.setdefault(row.job_id, row)
        self._read[scope] = read.after

    def _apply(self, page: ActivityPage) -> None:
        with self._changed:
            # Rows are kept in the order of their latest change, so Activity can order projects by recency.
            for entry in page.entries:
                if entry.event["kind"] == SEEN_ALL:
                    project = entry.event["data"].get("project")
                    for job, row in self._rows.items():
                        if (
                            isinstance(row, StudioActivityJob) and row.ended_at_ms is not None and not row.seen
                            and project in (None, row.project_id)
                        ):
                            self._rows[job] = row.model_copy(update={"seen": True})
                elif entry.event["kind"] == "seen":
                    if entry.activity is not None and entry.activity.job_id in self._rows:
                        self._rows[entry.activity.job_id] = entry.activity
                elif entry.activity is not None:
                    self._rows.pop(entry.activity.job_id, None)
                    self._rows[entry.activity.job_id] = entry.activity
            self._cursor = page.cursor
            self._changed.notify_all()
        for entry in page.entries:
            name = f"job:{entry.event['job_id']}"
            self._journal.append((name,), {name: HostEvent(page.cursor, entry)})
