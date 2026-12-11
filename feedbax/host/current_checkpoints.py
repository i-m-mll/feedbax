"""Read the current scientific value of authenticated checkpoint selections."""

from __future__ import annotations

from functools import cached_property
import json
from pathlib import Path
from sqlite3 import Row
from typing import TYPE_CHECKING

from feedbax.contracts.effective_success import BoundMember, HeldTrainSubject, Success
from feedbax.contracts.jobs import JobReceipt
from feedbax.contracts.manifest import training_run_manifest_id
from feedbax.contracts.receipt_validity import InputDifference
from feedbax.contracts.refusal import Refusal, UpdateNotSaved
from feedbax.contracts.request_refs import BestRank, RequestId
from feedbax.host.protocol import LIVE_STATES, can_resume_attempt
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.best_selection import rank_train_metric, ranked_requests
from feedbax.persistence.checkpoint_selection import CheckpointSelection, is_checkpoint_producer, requested_checkpoint_selection
from feedbax.persistence.checkpoint_publication import model_product, read_retained_checkpoint
from feedbax.persistence.completion import completion_checkpoint
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.method_checkpoint import read_method_checkpoint_manifest
from feedbax.persistence.outputs import (
    Bound, HostFacts, HostJob, Last, Pending, Read, Updates, bound_updates, resolve, train_publications,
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
        self.anchors: dict[RequestId, tuple[str | None, str | None]] = {}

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
                    payload = json.loads(row["launch"])["payload"]
                    produces = tuple(payload.get("checkpoint_catalog", ())) if request.startswith("train:") else None
                    jobs[request] = HostJob(row["id"], produces)
                break
            self.facts[request] = HostFacts(jobs=jobs, attempts=attempts, resumable=frozenset(resumable))
        return self.facts[request]

    def publications(self, request: RequestId) -> Publications:
        return train_publications(self.view, request, self.host_facts(request).attempts.get(request))

    def _belongs(self, row: Row, request: RequestId) -> bool:
        return (
            row["request"] == request
            and self.host._shares_scope(row, self.project, self.store_id)
            and (self.store_id is not None or json.loads(row["data"]).get("manifest_root") == self.root)
        )

    def _anchor(self, request: RequestId) -> tuple[str | None, str | None]:
        """Admission's native anchor of a Train and its successful tip, from the Host's rows."""
        if request in self.anchors:
            return self.anchors[request]
        anchor = tip = None
        if (ref := self.view.authored_ref(request)) is not None:
            attempt = self.view.read_receipt(ref).attempt
            if (row := self.host.get(attempt)) is not None:
                anchor, tip = self._native_anchor(row, request), attempt
        elif (live := self.host._live_job(self.project, request, self.store_id)) is not None:
            anchor = self._native_anchor(live, request)
        else:
            native = [
                row["id"] for row in self.host.db.execute(
                    "SELECT * FROM jobs WHERE project=? AND request=? AND continues IS NULL ORDER BY seq DESC",
                    (self.project, request),
                )
                if row["state"] != "reused" and self._belongs(row, request)
                and not json.loads(row["data"]).get("collected_train")
                and is_checkpoint_producer(json.loads(row["launch"]), continues=None, manifest_root=self.root)
            ]
            anchor = native[0] if len(native) == 1 else None
        self.anchors[request] = anchor, tip
        return anchor, tip

    def _native_anchor(self, row: Row | None, request: RequestId) -> str | None:
        while row is not None and self._belongs(row, request):
            if row["continues"] is None:
                launch, data = json.loads(row["launch"]), json.loads(row["data"])
                if is_checkpoint_producer(launch, continues=None, manifest_root=launch["payload"].get("manifest_root"),
                                          collected=data.get("collected_train", False)):
                    return row["id"]
                break
            row = self.host.get(row["continues"])
        return None

    def native_anchor(self, request: RequestId) -> str | None:
        """The Host row admission pins a Train's checkpoints to, until admission resolves them as the plan does."""
        try:
            return self._anchor(request)[0]
        except (KeyError, OSError, ValueError):
            return None

    def tip_for_anchor(self, row: Row) -> str | None:
        """Use the current successful tip only inside the explicitly chosen root."""
        request = row["request"]
        if not self._belongs(row, request):
            return None
        anchor, tip = self._anchor(request)
        return tip if anchor == row["id"] else None

    @inspect_without_recording()
    def compare(self, receipt: Success, launch: dict) -> InputDifference | None:
        for role, members in receipt.inputs.items():
            for bound in members:
                if (before := bound_updates(self.view.store, bound)) is None:
                    continue
                try:
                    checkpoint = (launch["payload"].get("canonical_request") or {}).get("checkpoint")
                    if isinstance(checkpoint, dict) and checkpoint.get("kind") == "best_rank":
                        after = self._best(BestRank.model_validate(checkpoint), bound)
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

    def _best(self, rule: BestRank, bound: BoundMember) -> _Updates:
        subject = bound.evaluation_subject
        assert subject is not None
        retained = {item.producer.id: item for item in subject.ranked_candidates}
        scores, models = {}, {}
        for candidate in rule.candidates:
            request = candidate.reference.request_id
            (current,) = resolve(Read(request, "checkpoint", Last()), self.view, self.host_facts(request))
            claim = retained.get(request)
            if (
                not isinstance(current, Bound) or claim is None
                or self.view.read_receipt(current.evidence.receipt).attempt != claim.attempt  # type: ignore[union-attr]
            ):
                raise ValueError(f"{request} lacks current authenticated evidence for {rule.metric!r}")
            ref = claim.receipt
            scores[request] = rank_train_metric(
                self.view.store, self.view.store.get_object(ref),
                JobReceipt(manifest_id=training_run_manifest_id(claim.attempt), manifest_sha256=ref.sha256),
                claim.attempt, rule.metric,
            ).value
            manifest, _ = read_retained_checkpoint(self.view.store, claim.checkpoint, claim.producer)
            models[request] = manifest.clock.completed_updates, model_product(manifest).content.sha256
        _, winner = ranked_requests(rule, scores)
        return winner, (models[winner],)


def compare_pinned_checkpoint(root: Path, receipt: Success, binding: dict) -> InputDifference | None:
    """Compare scientific values from an already authenticated Host selection."""
    if "terminal" in binding:
        return None  # Ordinary product comparison uses the pinned terminal receipt.
    store = ImmutableArtifactBlobProvider(root)
    for role, members in receipt.inputs.items():
        for bound in members:
            if (before := bound_updates(store, bound)) is None:
                continue
            if "held" in binding:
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
            elif "best_rank" in binding:
                completion = binding["completion"]
                selected = completion["request_id"], (_native_model(root, completion),)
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
