"""Resolve queued reuse reservations against the exact admitted inputs.

A reservation whose result has an output the Store does not keep and the Host no longer holds settles in two parts.
When its own inputs confirm the result, it is *confirmed*: its readers settle against the reserved receipt, and it
waits for them. It runs as soon as a job that reads it will execute, and is reused once none will.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import ExcludedProduct, LightOrigins, NotKeptProduct, Success, TerminalTrainSubject
from feedbax.contracts.execution_target import attempt_target
from feedbax.contracts.request_refs import BestRank
from feedbax.persistence.checkpoint_selection import requested_checkpoint_selection
from feedbax.host.live_evaluate import PLACEMENT_EVENT
from feedbax.host.protocol import HostError, LIGHT_ENTRYPOINT, MANAGED_ENTRYPOINTS
from feedbax.host.records import DeferredReuse
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import PublishedSuccess, SuccessView
from feedbax.persistence.store_damage import inspect_without_recording
from feedbax.validity.admission import decide_validity, validity_reason
from feedbax.validity.project_admission import (
    current_input_differences, file_differences, is_long, is_quick, request_kind, reuse_disposition,
)
from feedbax.validity.source import SourceCatalog

if TYPE_CHECKING:
    from feedbax.host.store import Store


DEFERRED_REUSE_SCHEMA = """
CREATE TABLE IF NOT EXISTS deferred_reuses (
    job TEXT PRIMARY KEY REFERENCES jobs(id),
    attempt TEXT NOT NULL REFERENCES jobs(id),
    receipt TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('selected','automatic','prerequisite','unconfirmed')),
    threshold_seconds REAL NOT NULL CHECK (threshold_seconds >= 0),
    roots TEXT NOT NULL,
    confirmed INTEGER NOT NULL DEFAULT 0
);
"""

_RESERVATION = TypeAdapter(DeferredReuse)


def upgrade_deferred_reuses(db: sqlite3.Connection) -> None:
    """Rebuild a reservation table of an earlier form, keeping its reservations with the source roots of their
    projections, and drop the projections."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(deferred_reuses)")}
    if "roots" in columns:
        return
    threshold = "threshold_seconds" if "threshold_seconds" in columns else "quick_seconds"
    confirmed = "d.confirmed" if "confirmed" in columns else "0"
    db.executescript(
        "BEGIN; ALTER TABLE deferred_reuses RENAME TO deferred_reuses_before; DROP INDEX IF EXISTS reuse_projection;"
        + DEFERRED_REUSE_SCHEMA
        + "INSERT INTO deferred_reuses(job, attempt, receipt, policy, threshold_seconds, roots, confirmed)"
        " SELECT d.job, d.attempt, d.receipt,"
        f" CASE d.policy WHEN 'unconfirmed_train' THEN 'unconfirmed' ELSE d.policy END, d.{threshold},"
        f" COALESCE(json_extract(p.observation, '$.roots'), '{{}}'), {confirmed}"
        " FROM deferred_reuses_before d LEFT JOIN deferred_projections p ON p.id=d.projection;"
        " DROP TABLE deferred_reuses_before; DROP TABLE deferred_projections; COMMIT;"
    )


_ROOTS = TypeAdapter(dict[str, Path])
_UNAVAILABLE = (KeyError, OSError, TypeError, ValueError)


class DeferredAdmissions:
    def __init__(self, store: Store):
        self.store = store
        self.db = store.db

    def _reservation(self, job: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM deferred_reuses WHERE job=?", (job,)).fetchone()

    def reserve(self, row: sqlite3.Row, job: dict, value: dict, roots: dict | None) -> None:
        """Reserve `value` for the queued `row`, with the source roots under which its result's traces recorded the
        files they read."""
        try:
            pending = _RESERVATION.validate_python(value)
            sources = _ROOTS.validate_python(roots)
            seconds = timedelta(seconds=pending.threshold_seconds).total_seconds()
            if (
                not job["launch"].get("project_root") or job["launch"]["warm_entrypoint"] not in MANAGED_ENTRYPOINTS
                or job["continues"] is not None or any(edge["publication"] for edge in job["edges"])
                or seconds < 0 or "run_key" not in job["data"]
                or sources.get("project") != Path(job["launch"]["project_root"]).resolve()
            ):
                raise ValueError("Deferred reuse requires a managed queued request with exact producer edges.")
            source = self.store.get(pending.attempt)
            if not self._same_request(row, source) or source["state"] != "succeeded":
                raise ValueError("Deferred reuse must name a successful attempt of the same request.")
            if not job["edges"] and not _not_kept(
                self.store._success_view(job["launch"]["payload"]["manifest_root"]).read_receipt(pending.receipt),
            ):
                raise ValueError("Deferred reuse requires exact producer edges or a result the Store does not keep.")
        except (*_UNAVAILABLE, OverflowError) as error:
            raise HostError("invalid_request", str(error)) from error
        self.db.execute(
            """INSERT INTO deferred_reuses(job, attempt, receipt, policy, threshold_seconds, roots)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                row["id"], pending.attempt, pending.receipt.model_dump_json(), pending.policy, seconds,
                _ROOTS.dump_json(sources).decode(),
            ),
        )

    @staticmethod
    def _same_request(row: sqlite3.Row, source: sqlite3.Row | None) -> bool:
        return source is not None and (
            source["project"], source["request"], json.loads(source["data"]).get("manifest_root"),
        ) == (row["project"], row["request"], json.loads(row["data"]).get("manifest_root"))

    def exact_source(self, row: sqlite3.Row) -> sqlite3.Row:
        """The attempt whose result `row` stands for: its reserved attempt when it was reused or is a confirmed
        reservation, else itself."""
        if row["state"] not in ("reused", "queued"):
            return row
        reservation = self._reservation(row["id"])
        if row["state"] == "queued" and (reservation is None or not reservation["confirmed"]):
            return row
        if reservation is None:
            raise ValueError("The retained admission has no exact result reference.")
        view = self.store._success_view(json.loads(row["data"])["manifest_root"])
        return self._source(row, reservation, view)

    def _source(self, row: sqlite3.Row, pending: sqlite3.Row, view: SuccessView) -> sqlite3.Row:
        source = self.store.get(pending["attempt"])
        ref = ContentObjectRef.model_validate_json(pending["receipt"])
        if (
            not self._same_request(row, source) or source["state"] != "succeeded"
            or view.attempt_ref(pending["attempt"]) != ref
            or ContentObjectRef.model_validate(json.loads(source["outcome"])["store_success"]) != ref
        ):
            raise ValueError("The retained admission no longer has its exact successful attempt.")
        return source

    def _published(self, row: sqlite3.Row, pending: sqlite3.Row, view: SuccessView) -> PublishedSuccess:
        source = self._source(row, pending, view)
        ref = ContentObjectRef.model_validate_json(pending["receipt"])
        if view.authored_ref(row["request"]) != ref:
            raise ValueError("The retained receipt is no longer the authored success.")
        success = view.read_owned_success(ref)
        if (success.receipt.attempt, success.receipt.request.id, success.receipt.target) != (
            source["id"], source["request"], attempt_target(json.loads(source["data"]).get("target")),
        ):
            raise ValueError("The retained receipt names a different attempt.")
        return success

    def discard(self, job: str) -> bool:
        return self.db.execute("DELETE FROM deferred_reuses WHERE job=?", (job,)).rowcount > 0

    def execute(self, row: sqlite3.Row, *, occupied: set[str] | None = None) -> None:
        if not self.discard(row["id"]):
            return
        launch = json.loads(row["launch"])
        selection = requested_checkpoint_selection(row["request"], launch)
        if row["request"].startswith("evaluate:") and selection is not None and selection.allows_gaps:
            (anchor,) = self.store._parents(row["id"], {}, completion=True)
            source = self.store.get(anchor)
            assert source is not None
            data = json.loads(row["data"])
            job = {"launch": launch, "data": data, "request": row["request"]}
            placement = self.store._place_evaluation(job, source, selection, occupied if occupied is not None else set())
            data.update(placement=placement["location"], placement_detail=placement)
            self.db.execute("UPDATE jobs SET data=? WHERE id=?", (json.dumps(data), row["id"]))
            self.store.append(row, PLACEMENT_EVENT, placement)

    @inspect_without_recording()
    def settle(self) -> None:
        """Settle every reservation that can be settled now, until none changes: a settled reservation can let its
        producer or its readers settle."""
        while True:
            before = self._reservations()
            for row in self.db.execute(
                """SELECT jobs.* FROM jobs JOIN deferred_reuses d ON d.job=jobs.id
                   WHERE NOT d.confirmed AND state='queued' AND delivery=0 AND stop_mode IS NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM edges e WHERE e.job=jobs.id AND NOT e.satisfied
                       AND NOT (NOT e.authenticated_completion AND EXISTS (
                           SELECT 1 FROM deferred_reuses p JOIN jobs producer ON producer.id=p.job
                           WHERE p.job=e.parent AND p.confirmed AND producer.state='queued'
                       ))
                   )
                   ORDER BY seq"""
            ).fetchall():
                launch = json.loads(row["launch"])
                store = ImmutableArtifactBlobProvider(Path(launch["payload"]["manifest_root"]))
                with store._exclusive_lock(), self.db:
                    self._settle(row, launch, SuccessView(store))
            for row in self.db.execute(
                """SELECT jobs.* FROM jobs JOIN deferred_reuses d ON d.job=jobs.id
                   WHERE d.confirmed AND state='queued' AND delivery=0 AND stop_mode IS NULL ORDER BY seq DESC"""
            ).fetchall():
                launch = json.loads(row["launch"])
                store = ImmutableArtifactBlobProvider(Path(launch["payload"]["manifest_root"]))
                with store._exclusive_lock(), self.db:
                    self._settle_on_demand(row, SuccessView(store))
            if self._reservations() == before:
                return

    def _reservations(self) -> set[tuple[str, int]]:
        return {(row[0], row[1]) for row in self.db.execute("SELECT job, confirmed FROM deferred_reuses")}

    def _released(self, row: sqlite3.Row, published: PublishedSuccess) -> bool:
        """Whether the reserved result has an output the Store does not keep and the Host does not hold."""
        return _not_kept(published.receipt) and self.db.execute(
            "SELECT 1 FROM held_outputs WHERE store_id=? AND request=? AND job=?",
            (row["store_id"], row["request"], published.receipt.attempt),
        ).fetchone() is None

    def _settle_on_demand(self, row: sqlite3.Row, view: SuccessView) -> None:
        """Run the confirmed reservation `row` if a job that reads it will execute, under its own policy, as a stale
        prerequisite runs; reuse it once none will."""
        readers = self.db.execute(
            """SELECT reader.state, reader.stop_mode, EXISTS (SELECT 1 FROM deferred_reuses WHERE job=reader.id)
               FROM edges JOIN jobs reader ON reader.id=edges.job WHERE edges.parent=?""",
            (row["id"],),
        ).fetchall()
        if any(
            state in ("assigned", "running", "stopping", "succeeded")
            or state == "queued" and stop_mode is None and not reserved
            for state, stop_mode, reserved in readers
        ):
            pending = self._reservation(row["id"])
            assert pending is not None
            threshold = timedelta(seconds=pending["threshold_seconds"])
            try:
                receipt = view.read_receipt(ContentObjectRef.model_validate_json(pending["receipt"]))
            except _UNAVAILABLE:
                receipt = None
            self._execute_or_block(
                row, pending, "its result is not kept",
                quick=lambda: receipt is not None and is_quick(receipt, threshold, view),
                long=lambda: is_long(request_kind(row["request"]), receipt, threshold, view),
            )
        elif not any(state == "queued" and stop_mode is None for state, stop_mode, _ in readers):
            pending = self._reservation(row["id"])
            assert pending is not None
            self.store.finished(row, {"outcome": "reused", "retained_attempt": pending["attempt"]})

    def _settle(self, row: sqlite3.Row, launch: dict, view: SuccessView) -> None:
        pending = self._reservation(row["id"])
        assert pending is not None
        try:
            published = self._published(row, pending, view)
        except _UNAVAILABLE:
            self._execute_or_block(row, pending, "its result cannot be read", quick=lambda: False, long=lambda: (
                is_long(request_kind(row["request"]), None, timedelta(), view)
            ))
            return
        threshold = timedelta(seconds=pending["threshold_seconds"])

        def quick() -> bool:
            return is_quick(published.receipt, threshold, view)

        def long() -> bool:
            return is_long(request_kind(row["request"]), published.receipt, threshold, view)

        try:
            origins, bindings = self._input_authority(row, launch, view)
            if any(isinstance(origin, ExcludedProduct) for origin in origins.values()) and self.store.exclude_empty_light(
                row, {key: value.model_dump(mode="json") for key, value in origins.items()},
            ):
                return
            equal = self._equal_inputs(row, published, view, origins, bindings)
        except _UNAVAILABLE as error:
            self._block(row, "dependency_corrupt", str(error))
            return
        if not equal:
            self._execute_or_block(row, pending, "an input it reads changed", quick=quick, long=long)
            return
        try:
            files = file_differences(view, published.receipt, SourceCatalog(_ROOTS.validate_json(pending["roots"])))
        except _UNAVAILABLE:
            self._execute_or_block(row, pending, "its result cannot be read", quick=quick, long=long)
            return
        validity = decide_validity(published.ref, file_differences=files)
        match reuse_disposition(validity, pending["policy"], quick=quick, long=long):
            case "reuse" if self._released(row, published):
                self.db.execute("UPDATE deferred_reuses SET confirmed=1 WHERE job=?", (row["id"],))
            case "reuse":
                if self.db.execute(
                    """SELECT 1 FROM jobs WHERE id=? AND state='queued' AND delivery=0
                       AND stop_mode IS NULL AND outcome IS NULL""",
                    (row["id"],),
                ).fetchone() is None:
                    return
                self.store.finished(row, {"outcome": "reused", "retained_attempt": pending["attempt"]})
            case "execute":
                self.execute(row)
            case "explicit_run":
                self._block(row, "explicit_run_required", "This request requires explicit Run.")
            case "unconfirmed":
                self._block_unconfirmed(row, validity_reason(validity) or "its result is out of date")

    def _input_authority(
        self, row: sqlite3.Row, launch: dict, view: SuccessView,
    ) -> tuple[LightOrigins, list[dict]]:
        from pydantic import TypeAdapter

        if launch["warm_entrypoint"] == LIGHT_ENTRYPOINT:
            raw = self.store.light_origins(row)
        elif row["request"].startswith("train:"):
            raw = self.store.train_dataset_origins(row, launch["payload"]) or {}
        else:
            raw = {}
        origins = TypeAdapter(LightOrigins).validate_python(raw)
        bindings = self.store.completion_bindings(row["id"])
        self.store.verify_completion_bindings(row, launch, bindings)
        for binding in bindings:
            if "best_rank" in binding:
                from feedbax.persistence.canonical_evaluate import best_bound_rank

                rank = BestRank.model_validate(launch["payload"]["canonical_request"]["checkpoint"])
                best_bound_rank(rank, binding, root=view.store.root)
            elif "terminal" in binding:
                pin = TerminalTrainSubject.model_validate(binding["terminal"])
                predecessor = launch["payload"]["canonical_request"]["checkpoint"]["request_id"]
                origins[predecessor] = pin.receipt
            elif row["request"].startswith("train:"):
                completion = binding["completion"]
                source = self.store.get(completion["producer_job_id"])
                if source is None:
                    raise ValueError("The pinned Train producer is unavailable.")
                origins[source["request"]] = ContentObjectRef.model_validate(self.store._light_receipt(view, source))
        return origins, bindings

    @staticmethod
    def _equal_inputs(
        row: sqlite3.Row, published: PublishedSuccess, view: SuccessView,
        origins: LightOrigins, bindings: list[dict],
    ) -> bool:
        if bindings and row["request"].startswith(("analyze:", "evaluate:")):
            from feedbax.host.current_checkpoints import compare_pinned_checkpoint

            (binding,) = bindings
            if compare_pinned_checkpoint(view.store.root, published.receipt, binding) is not None:
                return False
        return not current_input_differences(
            view, published.receipt, origins=origins, authenticate_origins=True,
        )

    def _execute_or_block(
        self, row: sqlite3.Row, pending: sqlite3.Row, reason: str, *, quick: Callable[[], bool], long: Callable[[], bool],
    ) -> None:
        if pending["policy"] == "unconfirmed" and long():
            self._block_unconfirmed(row, reason)
        elif pending["policy"] == "automatic" and not quick():
            self._block(row, "explicit_run_required", "This request requires explicit Run.")
        else:
            self.execute(row)

    def _block_unconfirmed(self, row: sqlite3.Row, reason: str) -> None:
        label = json.loads(row["data"]).get("label") or row["request"]
        self._block(row, "runs_unconfirmed", f"{label} was not confirmed to start: {reason}.")

    def _block(self, row: sqlite3.Row, code: str, message: str) -> None:
        self.store.finished(row, {"outcome": "blocked", "error": {"code": code, "message": message}})


def _not_kept(receipt: Success) -> bool:
    return any(isinstance(product, NotKeptProduct) for items in receipt.products.values() for product in items)
