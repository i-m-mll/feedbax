"""Remove Past Results, Restore and Empty Trash: the collection of a project's Store, as Studio and `feedbax store`
both ask for it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from feedbax.contracts.refusal import Refused, StoreRefused

if TYPE_CHECKING:
    from feedbax.contracts.project_io import TextProject
    from feedbax.jobs import JobService
    from feedbax.persistence.collection import Applied, Restored
    from feedbax.persistence.liveness import CollectionPlan, Days, Removal
    from feedbax.web.services.project_folder import ProjectFolderService


@dataclass(frozen=True)
class StoreCollection:
    folders: ProjectFolderService
    jobs: JobService

    def _roots(self, text: TextProject, keep: Days | None) -> dict[str, Any]:
        """What the plan is computed from: the project's periods (``keep`` in place of Keep Superseded when given),
        the requests its saved plan states, and the roots and refusals of every removal (`removal_roots`, which
        finishes an unfinished retirement first); refused when the Host cannot say which jobs may still run."""
        from feedbax.application.stored_regions import StoredRegionRegistries
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.liveness import keep_removed, keep_superseded, stated_requests
        from feedbax.persistence.receipt_summaries import ReceiptSummaries
        from feedbax.persistence.retirement import removal_roots

        store = ImmutableArtifactBlobProvider(text.store_path)
        settings = text.configuration.settings
        summaries = ReceiptSummaries.studio()
        roots = removal_roots(
            store, text.project, StoredRegionRegistries(self.folders.registries), self.jobs.host, summaries,
        )
        if roots.host:
            raise Refused(StoreRefused(detail="; ".join(roots.host)))
        return {
            "store": store, "stated": stated_requests(self.folders.saved_plan(text, publish_models=False).plan),
            "documents": roots.documents, "refusals": roots.refusals, "bindings": roots.bindings,
            "keep": keep_superseded(settings) if keep is None else keep, "keep_removed": keep_removed(settings),
            "summaries": summaries,
        }

    def plan(self, text: TextProject, keep: Days | None = None) -> CollectionPlan:
        """The collection plan of ``text``'s Store, which the Store keeps for `apply`."""
        from feedbax.persistence.collection import keep_plan, removals
        from feedbax.persistence.liveness import plan_collection

        roots = self._roots(text, keep)
        plan = replace(plan_collection(**roots, trash=removals(roots["store"])), keep_stated=keep is not None)
        keep_plan(roots["store"], plan)
        return plan

    def apply(self, text: TextProject, plan: str, keep: Days | None = None) -> Applied:
        """Remove what the collection plan ``plan`` lists and is still removable, into the trash, and empty the removals it
        lists, at the keep period the plan was made at, and name to the Host the jobs whose results are gone or that
        made none and are past that period (`forget_on_host`). Raises `ValueError` when the Store keeps no such plan or
        ``keep`` is another period, and `RetirementRefused` when its retirement is refused; nothing is removed then."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.collection import apply_collection, read_plan
        from feedbax.persistence.liveness import Days, forget_on_host
        from feedbax.project_environment import source_digest
        from feedbax.validity.source import source_catalog

        listed = read_plan(ImmutableArtifactBlobProvider(text.store_path), plan)
        stated = None if listed.keep is None else Days.read(listed.keep)
        if keep is not None and keep != stated:
            made = "the project's keep period" if stated is None else f"--keep {stated.json()}"
            raise ValueError(f"Plan {plan} was made with {made}, not --keep {keep.json()}; nothing was removed")
        roots = self._roots(text, stated)
        store = roots.pop("store")
        applied = apply_collection(store, listed, source=source_digest(source_catalog(None)), **roots)
        removed = () if applied.record is None else (item.attempt for item in applied.record.plan.attempts)
        forget_on_host(self.jobs.host, store, removed, keep=roots["keep"])
        return applied

    @staticmethod
    def empty(text: TextProject) -> tuple[Removal, ...]:
        """Delete everything the trash of ``text``'s Store holds."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.collection import empty_trash

        return empty_trash(ImmutableArtifactBlobProvider(text.store_path))

    @staticmethod
    def restore(text: TextProject, record: str | None) -> Restored:
        """Put back the removal ``record`` (a prefix naming one), or with none the newest the trash holds."""
        from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
        from feedbax.persistence.collection import restore

        return restore(ImmutableArtifactBlobProvider(text.store_path), record)
