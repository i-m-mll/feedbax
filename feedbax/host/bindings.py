"""Which jobs may still run, which requests' outputs a job reads, and what the jobs that may still run name in their
Store.

`may_run` and `read_requests` are the only statements of these two rules; the held-output release, the order of
ready jobs, the jobs a retirement reads and `bindings` are written on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sqlite3
from typing import Any

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import (
    BoundMember,
    CheckpointPublicationSource,
    EvaluationClosure,
    ExcludedProduct,
    HeldTrainSubject,
    MetricExclusion,
    RequestObject,
    TerminalTrainSubject,
)
from feedbax.contracts.job_bindings import JobBinding

DISMISSED_PREFIX = "activity/seen/"
"""The Host record that Dismiss writes for a settled job."""

_LIVE = "('queued','assigned','running','stopping')"
_UNSUCCESSFUL = "('failed','stopped','interrupted','blocked')"
_EITHER = "('queued','assigned','running','stopping','failed','stopped','interrupted','blocked')"


def may_run(job: str) -> str:
    """SQL: the job ``job`` (a table alias) may still run. It is queued, assigned, running or stopping; or it ended
    without success, no later job of its request in its Store succeeded, and it was not dismissed.

    The first clause names every state it admits, so that a read of one Store's jobs that may run is answered from
    the index on Store and state."""
    return f"""({job}.state IN {_EITHER} AND (
        {job}.state IN {_LIVE}
        OR (
            NOT EXISTS (
                SELECT 1 FROM jobs later
                WHERE later.store_id = {job}.store_id AND later.request = {job}.request AND later.seq > {job}.seq
                AND later.state IN ('succeeded', 'reused')
            )
            AND NOT EXISTS (SELECT 1 FROM records WHERE key = '{DISMISSED_PREFIX}' || {job}.id)
        )
    ))"""


def read_requests(job: str) -> str:
    """SQL: the requests whose outputs the job ``job`` (a table alias) reads: the request of each job its edges
    name, and each request whose receipt its delivery pins in ``retained``."""
    return f"""SELECT producer.request FROM edges JOIN jobs producer ON producer.id = edges.parent
        WHERE edges.job = {job}.id
        UNION SELECT key FROM json_each({job}.launch, '$.payload.retained')"""


def reads(job: str, request: str) -> str:
    """SQL: the job ``job`` (a table alias) reads the output of ``request`` (an SQL expression)."""
    return f"{request} IN ({read_requests(job)})"


def bindings(db: sqlite3.Connection, store_id: str) -> list[JobBinding]:
    """Each job of the Store ``store_id`` that may still run, with the request and document objects and the bound
    receipts its launch names, and the receipts of the producers its edges name. Two statements, whose rows are the
    jobs that may run and their edges."""
    jobs = db.execute(
        f"""SELECT job.id, job.request, job.state, json_extract(job.data, '$.label'), job.launch,
               (SELECT json_group_array(request) FROM ({read_requests('job')}))
            FROM jobs job WHERE job.store_id = ? AND {may_run('job')} ORDER BY job.seq""",
        (store_id,),
    ).fetchall()
    found = {
        job: _Found(job, request, state, label, tuple(sorted(set(json.loads(read)))))
        for job, request, state, label, launch, read in jobs
    }
    for (job, request, _, _, launch, _) in jobs:
        _launch(request, json.loads(launch).get("payload") or {}, found[job])
    for job, binding, outcome in db.execute(
        """SELECT edges.job, edges.binding, producer.outcome FROM edges JOIN jobs producer ON producer.id = edges.parent
           WHERE edges.job IN (SELECT value FROM json_each(?))""",
        (json.dumps(sorted(found)),),
    ):
        named = found[job]
        if outcome is not None and (receipt := json.loads(outcome).get("store_success")) is not None:
            named.receipt(receipt)
        if binding is not None:
            _edge(json.loads(binding), named)
    return [named.binding() for named in found.values()]


@dataclass
class _Found:
    job: str
    request: str
    state: str
    label: str | None
    reads: tuple[str, ...]
    requests: dict[str, RequestObject] = field(default_factory=dict)
    objects: dict[str, ContentObjectRef] = field(default_factory=dict)
    receipts: dict[str, ContentObjectRef] = field(default_factory=dict)
    publications: dict[str, CheckpointPublicationSource] = field(default_factory=dict)

    def binding(self) -> JobBinding:
        return JobBinding(
            job=self.job, request=self.request, state=self.state, label=self.label, reads=self.reads,
            requests=tuple(self.requests[key] for key in sorted(self.requests)),
            objects=tuple(self.objects[key] for key in sorted(self.objects)),
            receipts=tuple(self.receipts[key] for key in sorted(self.receipts)),
            publications=tuple(self.publications[key] for key in sorted(self.publications)),
        )

    def receipt(self, ref: ContentObjectRef | dict | list | None) -> None:
        if ref is not None:
            ref = ContentObjectRef.model_validate(ref)
            self.receipts[ref.sha256] = ref

    def request_object(self, request: RequestObject) -> None:
        self.requests[request.object.sha256] = request


def _launch(request: str, payload: dict[str, Any], found: _Found) -> None:
    """What a launch names, by its job's kind: a Train's request with its documents, the receipt of the Model it
    starts from and of its datasets; an Evaluate's request and its pinned Train subject; a light job's request with
    its documents, the receipts it pins, its checkpoint members and closure, and the requests it excludes."""
    if request.startswith("train:"):
        bound = payload["canonical_request"]
        found.request_object(RequestObject(id=request, object=bound["request"], documents=bound["documents"]))
        for ref in (
            bound.get("model_receipt"), (bound.get("start") or {}).get("receipt"),
            *bound.get("dataset_receipts", {}).values(), *payload.get("dataset_inputs", {}).values(),
        ):
            found.receipt(ref)
    elif request.startswith("evaluate:"):
        bound = payload["canonical_request"]
        found.request_object(RequestObject(id=request, object=bound["request"], documents=()))
        if (terminal := bound.get("terminal")) is not None:
            found.receipt(TerminalTrainSubject.model_validate(terminal).receipt)
        if (held := bound.get("held")) is not None:
            _held(HeldTrainSubject.model_validate(held), found)
    else:
        found.request_object(RequestObject.model_validate(payload["request"]))
        for ref in payload.get("retained", {}).values():
            found.receipt(ref)
        for member in payload.get("checkpoints", ()):
            _member(BoundMember.model_validate(member), found)
        if (closure := payload.get("closure")) is not None:
            _closure(EvaluationClosure.model_validate(closure), found)
        for excluded in payload.get("excluded", {}).values():
            _excluded(ExcludedProduct.model_validate(excluded), found)


def _edge(binding: dict[str, Any], found: _Found) -> None:
    """What an authenticated edge's binding names: a pinned terminal Model (with a Best ranking's candidates),
    held checkpoints, or checkpoint members with their closure."""
    if (terminal := binding.get("terminal")) is not None:
        found.receipt(TerminalTrainSubject.model_validate(terminal).receipt)
        for candidate in (binding.get("best_rank") or {}).get("candidates", ()):
            found.receipt(TerminalTrainSubject.model_validate(candidate["terminal"]).receipt)
    if (held := binding.get("held")) is not None:
        _held(HeldTrainSubject.model_validate(held), found)
    for member in binding.get("checkpoints") or ():
        _member(BoundMember.model_validate(member), found)
    if (closure := binding.get("closure")) is not None:
        _closure(EvaluationClosure.model_validate(closure), found)


def _member(member: BoundMember, found: _Found) -> None:
    if member.selection is not None:
        found.receipt(member.selection.receipt)
    if (subject := member.evaluation_subject) is not None:
        found.request_object(subject.producer)
        for source in subject.checkpoints:
            _publication(source, found)
        if subject.closure is not None:
            _closure(subject.closure, found)
        found.receipt(subject.terminal_receipt)
        for candidate in subject.ranked_candidates:
            found.receipt(candidate.receipt)
    if (model := member.checkpoint_model) is not None:
        found.request_object(model.producer)
        _publication(model.publication, found)
    if member.checkpoint_series is not None:
        _held(member.checkpoint_series, found)


def _held(held: HeldTrainSubject, found: _Found) -> None:
    found.request_object(held.producer)
    for source in held.checkpoints:
        _publication(source, found)
    if held.closure is not None:
        _closure(held.closure, found)


def _closure(closure: EvaluationClosure, found: _Found) -> None:
    _publication(closure.checkpoint, found)
    if closure.receipt is not None:
        found.receipt(closure.receipt)


def _publication(source: CheckpointPublicationSource, found: _Found) -> None:
    for ref in (source.transaction, source.train_binding):
        found.objects[ref.sha256] = ref
    found.publications[source.transaction.sha256] = source


def _excluded(excluded: ExcludedProduct, found: _Found) -> None:
    found.request_object(excluded.request)
    if isinstance(excluded.cause, MetricExclusion):
        found.receipt(excluded.cause.train)
    else:
        for member in excluded.cause.members.values():
            _excluded(member, found)
