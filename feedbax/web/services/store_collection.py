"""Remove Past Results, Restore and Empty Trash: the collection of a project's Store, as Studio and `feedbax store`
both ask for it."""

from __future__ import annotations

from dataclasses import dataclass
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
        """The collection plan of ``text``'s Store."""
        from feedbax.persistence.collection import removals
        from feedbax.persistence.liveness import plan_collection

        roots = self._roots(text, keep)
        return plan_collection(**roots, trash=removals(roots["store"]))

    def apply(self, text: TextProject, plan: str, keep: Days | None = None) -> Applied:
        """Remove what the collection plan ``plan`` lists, into the trash, and empty the removals it lists. Raises
        `CollectionChanged` when the plan is no longer ``plan`` and `RetirementRefused` when its retirement is
        refused; nothing is removed then."""
        from feedbax.persistence.collection import apply_collection
        from feedbax.project_environment import source_digest
        from feedbax.validity.source import source_catalog

        roots = self._roots(text, keep)
        return apply_collection(roots.pop("store"), plan, source=source_digest(source_catalog(None)), **roots)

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
