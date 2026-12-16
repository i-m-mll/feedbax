"""The Host evidence a backend keeps of the requests it has read, with the event cursor it was read at.

A read lists what it needs once, keeps it, and afterwards asks the Host only which requests an event after the cursor
touched; it reads those again and nothing else (list, then watch from the cursor). A request an event touched that the
read did not ask for is forgotten, to be read in full when it is asked for again. When the Host cannot say what
changed since the cursor, because its database is not the one read or the cursor is ahead of it, the evidence is
dropped and read again. An address is read again after this
backend admits at it, since an admission can give an address a job that no event names. An event that changes only its
own job's row, as a running producer's progress does, touches that job's request and not the requests that read it
(`feedbax.host.store.OWN_JOB_EVENTS`); a producer an asked request's job names is read again as an asked one is. How a finished
Evaluate's or Analyze's checkpoint input compares with the Store's checkpoints changes without an event, when a
checkpoint is damaged in place; the Store's journal names each damage record written or cleared, so a read after
which the journal names one, or cannot say what changed, asks the Host to compare the asked results again and
forgets the others.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, cast

from feedbax.contracts.request_refs import RequestId
from feedbax.host.client import HostClient
from feedbax.host.protocol import LIVE_STATES
from feedbax.host.protocol import HostCursor
from feedbax.host.records import HeldRequests, JobsSnapshot, TouchedRequests
from feedbax.feeds import Changed, Cursor
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider

_LAUNCH_READ = (*LIVE_STATES, "stopped", "failed", "interrupted", "blocked")
"""States whose rows a reader of kept evidence reads the launch of; the Host returns no other launch."""


@dataclass
class _Evidence:
    """One project's kept evidence in one Store, valid as of ``cursor``."""

    cursor: HostCursor
    store: Cursor
    """The Store journal's cursor when the kept checkpoint differences were compared."""
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)
    own: dict[RequestId, tuple[str, ...]] = field(default_factory=dict)
    """The jobs of each request read in full."""
    derived: set[RequestId] = field(default_factory=set)
    """The requests whose checkpoint evidence was read with their jobs."""
    differences: dict[str, Any] = field(default_factory=dict)
    catalogs: dict[RequestId, list[int]] = field(default_factory=dict)
    finished: dict[RequestId, list[int]] = field(default_factory=dict)
    retained: dict[RequestId, list[int]] = field(default_factory=dict)
    addresses: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The jobs recorded at each address read."""
    address_requests: dict[str, frozenset[RequestId]] = field(default_factory=dict)
    held: HeldRequests | None = None
    """The size of each output the Host holds of the requests read in full; None when the Store has no identity."""
    lock: Lock = field(default_factory=Lock)

    def forget(self, requests: Iterable[RequestId]) -> None:
        """Forget ``requests``, and the addresses whose jobs are theirs."""
        self._drop(requests)
        stale = [
            address for address, requests in self.address_requests.items() if not requests <= self.own.keys()
        ]
        for address in stale:
            del self.addresses[address], self.address_requests[address]

    def _drop(self, requests: Iterable[RequestId]) -> None:
        for request in requests:
            for job in self.own.pop(request, ()):
                self.differences.pop(job, None)
            self.derived.discard(request)
            for kept in (self.catalogs, self.finished, self.retained, self.held or {}):
                kept.pop(request, None)

    def apply(self, snapshot: JobsSnapshot, read: Collection[RequestId], addresses: Collection[str]) -> None:
        """Take in a Host read of the requests ``read`` with their checkpoint evidence, and of ``addresses``."""
        rows = cast(list[dict[str, Any]], snapshot["jobs"])
        full = set(snapshot.get("requests", read))
        jobs: dict[RequestId, list[str]] = {request: [] for request in full}
        for row in rows:
            # Whether a run is seen is Activity's; no evidence reads it, and Dismiss All Runs changes it with one event
            # that names no request.
            row.pop("seen_at_ms", None)
            self.rows[row["id"]] = row
            if row["request"] in jobs:
                jobs[row["request"]].append(row["id"])
        self._drop(read)
        if "held" in snapshot:
            kept_held = self.held or {}
            self.held = {request: held for request, held in kept_held.items() if request not in full} | snapshot["held"]
        self.own.update((request, tuple(ids)) for request, ids in jobs.items())
        self.derived.update(read)
        differences = snapshot.get("checkpoint_differences", {})
        self.differences.update(
            (job, difference) for request in read for job in jobs[request]
            if (difference := differences.get(job)) is not None
        )
        trains = {request for request in read if request.startswith("train:")}
        trains.update(row["request"] for row in rows if row["request"].startswith("train:"))
        for kept, read_values in (
            (self.catalogs, snapshot.get("checkpoint_catalogs", {})),
            (self.finished, snapshot.get("finished_checkpoints", {})),
            (self.retained, snapshot.get("retained_checkpoints", {})),
        ):
            for request in trains:
                if (value := read_values.get(request)) is None:
                    kept.pop(request, None)
                else:
                    kept[request] = value
        addressed = snapshot.get("attempt_addresses", {})
        for address in addresses:
            ids = tuple(job for job, named in addressed.items() if address in named)
            self.addresses[address] = ids
            self.address_requests[address] = frozenset(
                row["request"] for row in rows
                if row["request"] in full and (row["id"] in ids or row["data"].get("run_key") == address)
            )

    def compare(
        self, host: HostClient, project: str, root: str, store_id: str | None, requests: Collection[RequestId],
    ) -> None:
        """Read again how the kept finished Evaluates and Analyzes of ``requests`` compare with the Store's
        checkpoints."""
        jobs = sorted(
            job for request in requests if request.startswith(("analyze:", "evaluate:"))
            for job in self.own.get(request, ()) if self.rows[job]["state"] == "succeeded"
        )
        if not jobs:
            return
        differences = host.jobs_snapshot(
            project=project, start_host=False, include_launch=False, job_ids=jobs,
            checkpoint_admission=(root, sorted(requests)), live_store_id=store_id,
        ).get("checkpoint_differences", {})
        for job in jobs:
            if (difference := differences.get(job)) is None:
                self.differences.pop(job, None)
            else:
                self.differences[job] = difference

    def _wanted(self, requests: Collection[RequestId], addresses: Iterable[str]) -> set[RequestId]:
        """``requests``, and the requests of the jobs kept at ``addresses``."""
        return set(requests).union(*(self.address_requests.get(address, ()) for address in addresses))

    def producers(self, requests: Collection[RequestId], addresses: Iterable[str]) -> set[RequestId]:
        """The requests of the producers that the kept jobs of ``requests`` and at ``addresses`` name on their edges."""
        return {
            producer["request"] for request in self._wanted(requests, addresses) for job in self.own.get(request, ())
            for edge in self.rows[job]["edges"] if (producer := self.rows.get(edge["job_id"])) is not None
        }

    def snapshot(self, requests: Collection[RequestId], addresses: Collection[str]) -> JobsSnapshot:
        """What is kept of ``requests`` and the requests at ``addresses``, in the form of the Host's snapshot."""
        wanted = self._wanted(requests, addresses)
        ids = [job for request in sorted(wanted) for job in self.own.get(request, ())]
        parents = {edge["job_id"] for job in ids for edge in self.rows[job]["edges"]} - set(ids)
        jobs = [self.rows[job] for job in (*ids, *sorted(parents)) if job in self.rows]
        trains = {request for request in (*wanted, *(row["request"] for row in jobs)) if request.startswith("train:")}
        named: dict[str, list[str]] = {}
        for address in addresses:
            for job in self.addresses[address]:
                named.setdefault(job, []).append(address)
        snapshot = JobsSnapshot(
            cursor=self.cursor, jobs=jobs,
            checkpoint_differences={job: self.differences[job] for job in ids if job in self.differences},
            checkpoint_catalogs={request: self.catalogs[request] for request in trains if request in self.catalogs},
            finished_checkpoints={request: self.finished[request] for request in trains if request in self.finished},
            retained_checkpoints={request: self.retained[request] for request in trains if request in self.retained},
            attempt_addresses=named,
        )
        if self.held is not None:
            snapshot["held"] = {request: held for request, held in self.held.items() if request in wanted}
        return snapshot


class KeptHostEvidence:
    """One backend's Host evidence, by project, Store and Store identity."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._kept: dict[tuple[str, str, str | None], _Evidence] = {}

    def read(
        self, host: HostClient, *, project: str, root: str, store_id: str | None,
        requests: Collection[RequestId], addresses: Collection[str] = (),
    ) -> JobsSnapshot:
        """The Host's evidence of ``requests``: their jobs and the producer jobs their edges name, their checkpoint
        evidence, the jobs recorded at ``addresses`` and the requests of those jobs, and the size of each output the Host
        holds of those requests for the Store ``store_id``, as of the returned cursor. Raises the Host's error, keeping
        what it kept."""
        key = project, root, store_id
        with self._lock:
            evidence = self._kept.get(key)
        if evidence is not None:
            with evidence.lock:
                touched = host.touched_requests(project=project, after=evidence.cursor, live_store_id=store_id)
                if "read_again" not in touched:
                    return self._advance(host, evidence, touched, project, root, store_id, requests, addresses)
            with self._lock:
                if self._kept.get(key) is evidence:
                    del self._kept[key]
        journal = ImmutableArtifactBlobProvider(root).changes(None).cursor
        snapshot = self._read(host, project, root, store_id, requests, addresses)
        evidence = _Evidence(snapshot["cursor"], journal)
        evidence.apply(snapshot, set(requests), addresses)
        with self._lock:
            self._kept.setdefault(key, evidence)
        with evidence.lock:
            return evidence.snapshot(requests, addresses)

    def _advance(
        self, host: HostClient, evidence: _Evidence, touched: TouchedRequests, project: str, root: str,
        store_id: str | None, requests: Collection[RequestId], addresses: Collection[str],
    ) -> JobsSnapshot:
        """Bring ``evidence`` to the cursor of ``touched``, reading again what it names among what is asked and the
        producers the kept jobs of what is asked name."""
        changed = set(touched["requests"])
        asked = set(requests)
        journal = ImmutableArtifactBlobProvider(root).changes(evidence.store)
        damaged = not isinstance(journal, Changed) or any(name.startswith("integrity/") for name in journal.names)
        stale = changed | evidence.derived if damaged else changed
        producers = evidence.producers(asked, addresses) & stale
        evidence.forget(stale - asked)
        read = (asked - evidence.derived) | (changed & asked) | (producers - asked)
        unread = [address for address in addresses if address not in evidence.addresses]
        if read or unread:
            snapshot = self._read(host, project, root, store_id, read, unread)
            evidence.apply(snapshot, read, unread)
        if damaged:
            evidence.compare(host, project, root, store_id, asked - read)
        evidence.store = journal.cursor
        evidence.cursor = touched["cursor"]
        return evidence.snapshot(requests, addresses)

    def admitted(
        self, project: str, root: str, launched: Mapping[str, Collection[str]], reused: Mapping[str, str],
    ) -> None:
        """Read again on its next read each address an admission gave a job not yet kept there: a job it ``launched``
        at the address, or the job it ``reused`` there when that is a job of this Host, as the Host records only those."""
        with self._lock:
            kept = [evidence for (name, store, _), evidence in self._kept.items() if (name, store) == (project, root)]
        for evidence in kept:
            with evidence.lock:
                for address in launched.keys() | reused.keys():
                    named = set(launched.get(address, ()))
                    if (job := reused.get(address)) is not None and job in evidence.rows:
                        named.add(job)
                    if not named <= set(evidence.addresses.get(address, ())):
                        evidence.addresses.pop(address, None)
                        evidence.address_requests.pop(address, None)

    @staticmethod
    def _read(
        host: HostClient, project: str, root: str, store_id: str | None, requests: Collection[RequestId],
        addresses: Collection[str],
    ) -> JobsSnapshot:
        asked = sorted(requests)
        return host.jobs_snapshot(
            project=project, start_host=False, include_launch=True, launch_states=_LAUNCH_READ, requests=asked,
            standing_root=root, checkpoint_progress_root=root, checkpoint_admission=(root, asked),
            attempt_addresses=(root, sorted(addresses)) if addresses else None,
            live_store_id=store_id, held_store=store_id,
        )
