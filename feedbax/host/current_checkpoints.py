"""Read the current scientific value of authenticated checkpoint selections."""

from __future__ import annotations

from functools import cached_property
import json
from pathlib import Path
from sqlite3 import Row
from typing import TYPE_CHECKING

from feedbax.contracts.effective_success import (
    BoundMember, HeldTrainSubject, Success, TerminalTrainSubject, last_checkpoint, read_success_object,
)
from feedbax.contracts.receipt_validity import InputDifference
from feedbax.contracts.refusal import Refusal, UpdateNotSaved
from feedbax.contracts.request_refs import BestRank, RequestId
from feedbax.host.protocol import LIVE_STATES
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.best_selection import Ranked, Waiting, rank_best
from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.outputs import (
    Bound, HostFacts, HostJob, Pending, Read, Updates, bound_updates, checkpoint_read, launch_checkpoint, resolve,
    series_gaps, train_publications,
)
from feedbax.persistence.store_damage import inspect_without_recording

if TYPE_CHECKING:
    from feedbax.host.store import Store
    from feedbax.persistence.outputs import Publications


type _Updates = tuple[RequestId, tuple[tuple[int, str], ...]]
"""A Train and its bound updates, each with its Model's digest, in requested order."""


class CurrentCheckpoints:
    """One project Store's current Train checkpoints, as the resolver reads them for this Host."""

    def __init__(self, host: Store, view: SuccessView, project: str):
        self.host = host
        self.view = view
        self.project = project
        self.root = str(view.store.root)
        self.facts: dict[RequestId, HostFacts] = {}

    @cached_property
    def store_id(self) -> str | None:
        return self.view.store.read_store_id()

    def host_facts(self, request: RequestId) -> HostFacts:
        """The Host's live job of ``request`` in this project's Store with the updates it will save, and its newest
        attempt there."""
        if request not in self.facts:
            jobs, attempts, resumable = {}, {}, set()
            scope, identity = (
                ("store_id=?", self.store_id) if self.store_id is not None
                else ("store_id IS NULL AND project=?", self.project)
            )
            for row in self.host.db.execute(
                f"""SELECT jobs.* FROM job_requests r INDEXED BY job_requests_by_request CROSS JOIN jobs ON jobs.id = r.job
                    WHERE r.request=? AND {scope} AND state != 'reused' ORDER BY seq DESC""",
                (request, identity),
            ):
                if not self._belongs(row):
                    continue
                attempts.setdefault(request, row["id"])
                if row["state"] in ("stopped", "interrupted") and row["resumable"]:
                    resumable.add(request)
                if row["state"] in LIVE_STATES:
                    from feedbax.host.store import _train_launch

                    produces = _train_launch(row).saved_updates if request.startswith("train:") else None
                    jobs[request] = HostJob(row["id"], produces)
                break
            receipts = {}
            for row in self.host.db.execute(
                f"""SELECT jobs.* FROM job_requests r INDEXED BY job_requests_by_request CROSS JOIN jobs ON jobs.id = r.job
                    WHERE r.request=? AND {scope} AND state='succeeded'""",
                (request, identity),
            ):
                if self._belongs(row) and (
                    recorded := ((json.loads(row["outcome"]) or {}).get("completion") or {}).get("receipt")
                ) is not None:
                    receipts[row["id"]] = recorded["manifest_sha256"]
            held = frozenset(
                digest for (digest,) in self.host.db.execute(
                    "SELECT sha256 FROM held_outputs WHERE store_id=? AND request=?", (self.store_id, request),
                )
            )
            self.facts[request] = HostFacts(
                jobs=jobs, attempts=attempts, scratch=held, resumable=frozenset(resumable), receipts=receipts,
            )
        return self.facts[request]

    def publications(self, request: RequestId) -> Publications:
        return train_publications(self.view, request, self.host_facts(request).attempts.get(request))

    def _belongs(self, row: Row) -> bool:
        return (
            self.host._shares_scope(row, self.project, self.store_id)
            and (self.store_id is not None or json.loads(row["data"]).get("manifest_root") == self.root)
        )

    @inspect_without_recording()
    def compare(self, receipt: Success, launch: dict) -> InputDifference | None:
        for role, members in receipt.inputs.items():
            for bound in members:
                if (before := bound_updates(self.view.store, bound)) is None:
                    continue
                try:
                    reader = launch_checkpoint(receipt.request.id, launch["payload"])
                    if reader is not None and isinstance(reader[1], BestRank):
                        after = self._best(reader[1])
                    elif (
                        reader is not None
                        and (read := checkpoint_read(reader[1])) is not None and isinstance(read.items, Updates)
                    ):
                        after = self._updates(read, gaps=series_gaps(reader[1]))
                    elif (
                        bound.checkpoint_bound or bound.evaluation_subject is None
                        or bound.evaluation_subject.terminal_receipt is None
                    ):
                        raise ValueError("the receipt has no verifiable selection rule")
                    else:
                        return None  # Terminal subjects are compared as ordinary current products.
                except (KeyError, OSError, ValueError) as error:
                    return _input_change(role, bound, f"Current checkpoint selection is unavailable: {error}")
                return _compare(role, bound, before, after)
        return None

    def _updates(self, read: Read, *, gaps: bool) -> _Updates:
        assert isinstance(read.items, Updates)
        results = resolve(read, self.view, self.host_facts(read.producer))
        bound = []
        for update, result in zip(read.items.updates, results, strict=True):
            match result:
                case Bound():
                    bound.append((update, result.content.sha256))
                case UpdateNotSaved() if gaps:
                    pass
                case Pending():
                    raise ValueError(f"update {update} is not saved yet")
                case Refusal():
                    raise ValueError(result.text())
        return read.producer, tuple(bound)

    def _best(self, rule: BestRank) -> _Updates:
        ranking = rank_best(rule, self.view, self.host_facts)
        if not isinstance(ranking, Ranked):
            raise ValueError(
                "a candidate's result is not saved yet" if isinstance(ranking, Waiting) else ranking.text()
            )
        pin, _ = ranking.candidates[ranking.winner]
        success = self.view.read_receipt(pin.receipt)
        last = last_checkpoint(success)
        assert last is not None
        return success.request.id, ((last.update, pin.model.content.sha256),)


def compare_pinned_checkpoint(root: Path, receipt: Success, binding: dict) -> InputDifference | None:
    """Compare scientific values from an already authenticated Host selection."""
    if ("terminal" in binding and "best_rank" not in binding) or "synthesized" in binding:
        return None  # Ordinary product comparison uses the pinned receipt.
    store = ImmutableArtifactBlobProvider(root)
    for role, members in receipt.inputs.items():
        for bound in members:
            if (before := bound_updates(store, bound)) is None:
                continue
            if "terminal" in binding:
                winner = TerminalTrainSubject.model_validate(binding["terminal"])
                success = read_success_object(winner.receipt, store.get_object)
                last = last_checkpoint(success)
                assert last is not None
                selected = success.request.id, ((last.update, winner.model.content.sha256),)
            elif "held" in binding:
                pin = HeldTrainSubject.model_validate(binding["held"])
                selected = pin.producer.id, tuple(
                    (manifest.clock.completed_updates, model_product(manifest).content.sha256)
                    for manifest, _ in (read_retained_checkpoint(store, source, pin.producer) for source in pin.checkpoints)
                )
            elif "checkpoints" in binding:
                members = [BoundMember.model_validate(item) for item in binding["checkpoints"]]
                selected = members[0].checkpoint_model.producer.id, tuple(
                    (member.checkpoint_model.publication.pointer.completed_updates, member.content.sha256)
                    for member in members
                )
            else:
                raise ValueError("The retained result's binding names no Train subject.")
            return _compare(role, bound, before, selected)
    raise ValueError("The retained result does not name an authenticated checkpoint input.")


def _compare(role: str, bound: BoundMember, before: _Updates, after: _Updates) -> InputDifference | None:
    if before == after:
        return None
    if bound.checkpoint_model is not None:
        return _input_change(role, bound, "The selected Train checkpoint model changed.")
    if bound.checkpoint_series is not None:
        return _input_change(role, bound, "The selected Train checkpoints or their models changed.")
    return _input_change(role, bound, "The selected Train subject, checkpoint coverage, or model changed.")


def _input_change(role: str, bound: BoundMember, detail: str) -> InputDifference:
    return InputDifference(kind="input", role=role, member=bound.key, before=bound.content, after=None, detail=detail)
