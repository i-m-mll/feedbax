"""Read the current scientific value of authenticated checkpoint selections."""

from __future__ import annotations

from functools import cached_property
import json
from pathlib import Path
from sqlite3 import Row
from typing import TYPE_CHECKING

from feedbax.contracts.effective_success import BoundMember, HeldTrainSubject, Success, TerminalTrainSubject, read_success_object
from feedbax.contracts.receipt_validity import InputDifference
from feedbax.contracts.refusal import Refusal, UpdateNotSaved
from feedbax.contracts.request_refs import BestRank, RequestId
from feedbax.host.protocol import LIVE_STATES, can_resume_attempt
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.best_selection import Ranked, Waiting, rank_best
from feedbax.persistence.checkpoint_selection import CheckpointSelection, requested_checkpoint_selection
from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
from feedbax.persistence.completion import completion_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.persistence.outputs import (
    Bound, HostFacts, HostJob, Pending, Read, Updates, bound_updates, resolve, train_publications,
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
                f"SELECT * FROM jobs WHERE {scope} AND request=? AND state != 'reused' ORDER BY seq DESC",
                (identity, request),
            ):
                if not self._belongs(row, request):
                    continue
                attempts.setdefault(request, row["id"])
                if row["state"] in ("stopped", "interrupted") and can_resume_attempt(
                    row["state"], row["checkpoint"], row["delivery"],
                ):
                    resumable.add(request)
                if row["state"] in LIVE_STATES:
                    from feedbax.host.store import _train_launch

                    produces = _train_launch(row).saved_updates if request.startswith("train:") else None
                    jobs[request] = HostJob(row["id"], produces)
                break
            receipts = {}
            for row in self.host.db.execute(
                f"SELECT * FROM jobs WHERE {scope} AND request=? AND state='succeeded'",
                (identity, request),
            ):
                if self._belongs(row, request) and (
                    recorded := (json.loads(row["outcome"]) or {}).get("receipt")
                ) is not None:
                    receipts[row["id"]] = recorded["manifest_sha256"]
            self.facts[request] = HostFacts(
                jobs=jobs, attempts=attempts, resumable=frozenset(resumable), receipts=receipts,
            )
        return self.facts[request]

    def publications(self, request: RequestId) -> Publications:
        return train_publications(self.view, request, self.host_facts(request).attempts.get(request))

    def _belongs(self, row: Row, request: RequestId) -> bool:
        return (
            row["request"] == request
            and self.host._shares_scope(row, self.project, self.store_id)
            and (self.store_id is not None or json.loads(row["data"]).get("manifest_root") == self.root)
        )

    @inspect_without_recording()
    def compare(self, receipt: Success, launch: dict) -> InputDifference | None:
        for role, members in receipt.inputs.items():
            for bound in members:
                if (before := bound_updates(self.view.store, bound)) is None:
                    continue
                try:
                    checkpoint = (launch["payload"].get("canonical_request") or {}).get("checkpoint")
                    if isinstance(checkpoint, dict) and checkpoint.get("kind") == "best_rank":
                        after = self._best(BestRank.model_validate(checkpoint))
                    elif (selection := requested_checkpoint_selection(receipt.request.id, launch)) is not None:
                        after = self._updates(before[0], selection)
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

    def _updates(self, request: RequestId, selection: CheckpointSelection) -> _Updates:
        results = resolve(
            Read(request, "checkpoint", Updates(selection.coordinates)), self.view, self.host_facts(request),
        )
        bound = []
        for update, result in zip(selection.coordinates, results, strict=True):
            match result:
                case Bound():
                    bound.append((update, result.content.sha256))
                case UpdateNotSaved() if selection.allows_gaps:
                    pass
                case Pending():
                    raise ValueError(f"update {update} is not saved yet")
                case Refusal():
                    raise ValueError(result.text())
        return request, tuple(bound)

    def _best(self, rule: BestRank) -> _Updates:
        ranking = rank_best(rule, self.view, self.host_facts)
        if not isinstance(ranking, Ranked):
            raise ValueError(
                "a candidate's result is not saved yet" if isinstance(ranking, Waiting) else ranking.text()
            )
        pin, _ = ranking.candidates[ranking.winner]
        success = self.view.read_receipt(pin.receipt)
        assert success.continuation is not None
        return success.request.id, ((success.continuation.clock.completed_updates, pin.model.content.sha256),)


def compare_pinned_checkpoint(root: Path, receipt: Success, binding: dict) -> InputDifference | None:
    """Compare scientific values from an already authenticated Host selection."""
    if "terminal" in binding and "best_rank" not in binding:
        return None  # Ordinary product comparison uses the pinned terminal receipt.
    store = ImmutableArtifactBlobProvider(root)
    for role, members in receipt.inputs.items():
        for bound in members:
            if (before := bound_updates(store, bound)) is None:
                continue
            if "terminal" in binding:
                winner = TerminalTrainSubject.model_validate(binding["terminal"])
                success = read_success_object(winner.receipt, store.get_object)
                assert success.continuation is not None
                selected = success.request.id, (
                    (success.continuation.clock.completed_updates, winner.model.content.sha256),
                )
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
                selection = binding["checkpoint_selection"]
                publications = selection["members"]
                source = publications[0] if publications else selection["closure"]["product"]
                selected = source["request_id"], tuple(_native_model(root, member) for member in publications)
            return _compare(role, bound, before, selected)
    raise ValueError("The retained result does not name an authenticated checkpoint input.")


def _native_model(root: Path, publication: dict) -> tuple[int, str]:
    checkpoint = completion_checkpoint(root, publication["checkpoint"])
    manifest = read_method_checkpoint_manifest(checkpoint.checkpoint_root, checkpoint.pointer)
    return checkpoint.completed_updates, model_product(manifest).content.sha256


def _compare(role: str, bound: BoundMember, before: _Updates, after: _Updates) -> InputDifference | None:
    if before == after:
        return None
    if bound.checkpoint_model is not None:
        return _input_change(role, bound, "The selected Train checkpoint model changed.")
    if bound.checkpoint_series is not None:
        return _input_change(role, bound, "The selected Train checkpoints or their models changed.")
    return _input_change(role, bound, "The selected Train subject, checkpoint coverage, or model changed.")


def _input_change(role: str, bound: BoundMember, detail: str) -> InputDifference:
    return InputDifference(role=role, member=bound.key, before=bound.content, after=None, detail=detail)
