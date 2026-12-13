"""The statuses a backend keeps of one project's requests in one Store, across revisions and compile sessions.

A status is a request's attempt evidence as `PlanJobReader.read_plan_attempts` reads it, with what the read found at
the request's rows' addresses. It is kept by request id and stands until a name drops it: an event of the request, a
Store name or recorded file its status read, or the same of a request it reads, as the caller says. A read that began
before a drop of one of its requests does not keep that request.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType

from feedbax.contracts.request_refs import RequestId
from feedbax.jobs import PlanJobAttempt, PlanJobAttempts


@dataclass(frozen=True)
class _Read:
    began: int
    """The epoch the read began at: what was dropped after it is not taken from it."""
    attempts: PlanJobAttempts


@dataclass(frozen=True)
class Kept:
    """What a check takes from the kept statuses: the evidence of the requests found, and those to read."""

    attempts: PlanJobAttempts
    missing: frozenset[RequestId]


class KeptStatuses:
    """One project's kept statuses in one Store."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._epoch = 0
        self._floor = 0
        """The epoch of the last drop of everything."""
        self._reads: dict[int, _Read] = {}
        self._held: Counter[int] = Counter()
        """By read, how many requests and addresses it holds."""
        self._requests: dict[RequestId, int] = {}
        self._addresses: dict[str, int] = {}
        self._dropped: dict[str, int] = {}
        """By request or address, the epoch of its latest drop."""

    def begin(self) -> int:
        """The epoch a read begins at, which it passes to `keep`."""
        with self._lock:
            return self._epoch

    def kept(
        self, requests: Collection[RequestId], addresses: Mapping[RequestId, Collection[str]],
        unheld: Callable[[Collection[RequestId]], frozenset[RequestId]],
    ) -> Kept:
        """The kept statuses of ``requests`` whose ``addresses`` were all read with them and which ``unheld`` does not
        name; ``unheld`` is told the requests found, and names those whose Store reads are no longer followed."""
        with self._lock:
            found = {
                request for request in requests
                if request in self._requests and all(address in self._addresses for address in addresses.get(request, ()))
            }
            found -= unheld(found)
            return Kept(self._joined(found, {address for request in found for address in addresses.get(request, ())}),
                        frozenset(requests) - found)

    def _joined(self, requests: Collection[RequestId], addresses: Collection[str]) -> PlanJobAttempts:
        if not requests:
            return PlanJobAttempts(MappingProxyType({}), True)
        sources = sorted({self._requests[request] for request in requests} | {self._addresses[address] for address in addresses})
        by_request: dict[RequestId, tuple[PlanJobAttempt, ...]] = {}
        by_address: dict[str, tuple[PlanJobAttempt, ...]] = {}
        for address in addresses:
            if (attempts := self._reads[self._addresses[address]].attempts.by_address.get(address)) is not None:
                by_address[address] = attempts
                read = self._reads[self._addresses[address]].attempts.by_request
                by_request.update(
                    (attempt.request_id, read[attempt.request_id]) for attempt in attempts
                    if attempt.request_id is not None and attempt.request_id in read
                )
        by_request.update((request, self._reads[self._requests[request]].attempts.by_request[request]) for request in requests)
        producers: set[RequestId] = set()
        held: dict[RequestId, int] = {}
        catalogs: dict[RequestId, tuple[int, ...]] = {}
        finished: dict[RequestId, tuple[int, ...]] = {}
        retained: dict[RequestId, tuple[int, ...]] = {}
        for source in sources:
            read = self._reads[source]
            fresh = self._fresh(read.began)
            producers.update(request for request in read.attempts.checkpoint_producers if fresh(request))
            for joined, of_read in (
                (catalogs, read.attempts.checkpoint_catalogs), (finished, read.attempts.finished_checkpoints),
                (retained, read.attempts.retained_checkpoints),
            ):
                joined.update((request, value) for request, value in of_read.items() if fresh(request))
            held.update(
                (request, sum(sizes.values())) for request, sizes in read.attempts.held.items() if fresh(request)
            )
        return PlanJobAttempts(
            MappingProxyType(by_request), True, frozenset(producers), MappingProxyType(catalogs),
            MappingProxyType(finished), MappingProxyType(retained), MappingProxyType(by_address),
            MappingProxyType(held),
        )

    def _fresh(self, began: int) -> Callable[[str], bool]:
        dropped = self._dropped
        return lambda key: dropped.get(key, 0) <= began

    def keep(
        self, began: int, attempts: PlanJobAttempts, requests: Iterable[RequestId], addresses: Iterable[str],
    ) -> None:
        """Keep the statuses of ``requests`` and what was read at ``addresses`` from ``attempts``, a read begun at
        ``began``, except those dropped since. A read without the Host's answer keeps nothing."""
        if not attempts.host_answered:
            return
        with self._lock:
            if began < self._floor:
                return
            self._epoch += 1
            source = self._epoch
            self._reads[source] = _Read(began, attempts)
            fresh = self._fresh(began)
            for table, keys in ((self._requests, (request for request in requests if request in attempts.by_request)),
                                (self._addresses, addresses)):
                for key in keys:
                    if fresh(key):
                        self._release(table.get(key))
                        table[key] = source
                        self._held[source] += 1
            if not self._held[source]:
                del self._reads[source], self._held[source]

    def drop(self, requests: Iterable[RequestId], addresses: Iterable[str]) -> None:
        """Drop the statuses of ``requests`` and what was read at ``addresses``, including from a read in progress."""
        with self._lock:
            self._epoch += 1
            for table, keys in ((self._requests, requests), (self._addresses, addresses)):
                for key in keys:
                    self._dropped[key] = self._epoch
                    self._release(table.pop(key, None))

    def drop_all(self) -> None:
        with self._lock:
            self._epoch += 1
            self._floor = self._epoch
            self._reads.clear()
            self._held.clear()
            self._requests.clear()
            self._addresses.clear()
            self._dropped.clear()

    def _release(self, source: int | None) -> None:
        if source is None:
            return
        self._held[source] -= 1
        if not self._held[source]:
            del self._reads[source], self._held[source]
