"""Studio's held view of host jobs, kept current by one follower of the host event stream."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from threading import Condition
from time import monotonic

from feedbax.contracts.jobs import (
    StudioActivityJob,
    StudioJobEventHistory,
    StudioJobSnapshot,
    StudioLocalSession,
)
from feedbax.feeds import Answer, Changed, Cursor, Follower, ReadAgain
from feedbax.host import HostError
from feedbax.jobs import (
    ActivityEntry,
    ActivityPage,
    ActivitySnapshot,
    InvalidJobRecord,
    JobService,
    history_events,
    stream_events,
)

_FOLLOW_WAIT = 5.0
# While the host is unreachable, probe it from this delay, doubling to the limit, so reads recover soon after it answers.
_PROBE_DELAY = 0.05
_PROBE_LIMIT = 1.0
_LOG_LIMIT = 8192
_PAGE_LIMIT = 256


class FollowerStopped(Exception):
    """The follower cannot answer: it met an error it is reloading after, or it has stopped."""


def _project_of(row: StudioActivityJob | InvalidJobRecord) -> str:
    return row.project if isinstance(row, InvalidJobRecord) else row.project_id


class JobActivity:
    """Answer job reads from state learned from the host's events, never from a read-time host call.

    One `Follower` follows the host's events. Each page is applied to the held Activity rows before its events join
    the log that every Studio event stream reads, so a held snapshot's cursor is at or past every event any window
    has received. Ranges older than the log are read from the host. When the host cannot say what changed since the
    held cursor (its database was replaced), or applying a page failed, every row is read again, and a stream whose
    cursor is of an earlier database is answered `ReadAgain`.
    """

    def __init__(self, service: JobService) -> None:
        self._service = service
        self._changed = Condition()
        self._follower: Follower | None = None
        self._subscription = ExitStack()
        self._stopped = False
        self._loaded = False
        self._error: Exception | None = None
        self._rows: dict[str, StudioActivityJob | InvalidJobRecord] = {}
        self._cursor = Cursor("", 0)
        self._log: deque[ActivityEntry] = deque()
        self._log_floor = 0

    def cursor(self) -> Cursor:
        """The host cursor the held state is at."""
        with self._changed:
            self._await_loaded()
            return self._cursor

    def snapshot(self, *, project: str | None = None) -> StudioJobSnapshot:
        with self._changed:
            self._await_loaded()
            rows = [row for row in self._rows.values() if project is None or _project_of(row) == project]
            return StudioJobSnapshot(
                jobs=[row for row in rows if isinstance(row, StudioActivityJob)],
                unreadable=[row.unreadable() for row in rows if isinstance(row, InvalidJobRecord)],
                cursor=self._cursor.position, oldest_cursor=0,
                sessions=[StudioLocalSession()],
            )

    def events(
        self, *, after: Cursor, projects: tuple[str, ...], wait: float, machine: bool,
    ) -> tuple[Cursor, StudioJobEventHistory] | ReadAgain:
        """The held cursor and the events after ``after``, waiting up to ``wait`` seconds for one; ``ReadAgain`` for a
        cursor of another host database or ahead of the held one."""
        with self._changed:
            self._await_loaded()
            if after.instance != self._cursor.instance or after.position > self._cursor.position:
                return ReadAgain(self._cursor)
            floor = self._log_floor
        if after.position < floor:
            page = self._service.events(after=after, projects=projects, wait=0, machine=machine)
            if isinstance(page, ReadAgain):
                return page
            if page.cursor > floor:
                page = page.model_copy(update={
                    "cursor": floor, "events": [event for event in page.events if event.cursor <= floor],
                })
            return Cursor(after.instance, floor), page
        deadline = monotonic() + wait
        with self._changed:
            while (
                self._cursor == after and self._error is None and (remaining := deadline - monotonic()) > 0
            ):
                self._changed.wait(remaining)
            self._await_loaded()
            if after.instance != self._cursor.instance:
                return ReadAgain(self._cursor)
            entries = [entry for entry in self._log if entry.event["cursor"] > after.position][:_PAGE_LIMIT]
            cursor = entries[-1].event["cursor"] if len(entries) == _PAGE_LIMIT else self._cursor.position
            return self._cursor, StudioJobEventHistory(
                cursor=cursor, oldest_cursor=0,
                events=stream_events(entries, projects=projects, machine=machine),
            )

    def history(self, *, after: int, project: str, through: int) -> StudioJobEventHistory:
        with self._changed:
            self._await_loaded()
            instance = self._cursor.instance
            if after >= self._log_floor and through <= self._cursor.position:
                return StudioJobEventHistory(
                    cursor=through, oldest_cursor=0,
                    events=history_events(
                        [entry for entry in self._log if after < entry.event["cursor"] <= through], project=project,
                    ),
                )
        return self._service.event_history(after=Cursor(instance, after), project=project, through=through)

    def advance(self) -> None:
        """Return once the follower has applied every event the host holds now, so this server's own writes are
        visible to its next read."""
        with self._changed:
            if not self._loaded:
                return
        try:
            head = self._service.activity_page(after=None, wait=0).cursor
        except HostError as error:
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

    def _await_loaded(self) -> None:
        if self._stopped:
            raise FollowerStopped("Studio has stopped following host jobs.")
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
            raise FollowerStopped("Studio has stopped following host jobs.")
        if isinstance(self._error, HostError):
            raise self._error
        if self._error is not None:
            raise FollowerStopped(f"Studio is reloading host jobs after {self._error!r}.") from self._error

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
            self._log_floor = snapshot.cursor.position
            self._log.clear()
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
            self._log.extend(page.entries)
            while len(self._log) > _LOG_LIMIT:
                self._log_floor = self._log.popleft().event["cursor"]
            self._cursor = page.cursor
            self._changed.notify_all()
