from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from feedbax.contracts.artifact_custody import (
    ContentLeaseRecord,
    ContentRetentionTarget,
    ContentRootRecord,
)
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import ContentRetentionError
from tests.support.store_walk import walked

pytestmark = pytest.mark.feedbax_contract


def _object_target(reference) -> ContentRetentionTarget:
    return ContentRetentionTarget(ref_kind="object", object=reference)


def test_tree_root_holds_its_full_closure_and_nothing_else(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    tree_ref = provider.store_tree_members({"one": provider.store_object(b"one"), "two": provider.store_object(b"two")})
    orphan = provider.store_object(b"orphan")
    provider.register_root(
        ContentRootRecord(
            root_id="export:one",
            root_kind="export",
            targets=(ContentRetentionTarget(ref_kind="tree", tree=tree_ref),),
        )
    )

    assert walked(provider) == {
        tree_ref.descriptor.sha256,
        *(entry.object.sha256 for entry in provider.get_tree(tree_ref).files),
    }
    assert orphan.sha256 not in walked(provider)


def test_expired_lease_still_holds_until_explicit_release(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"expired-but-live")
    provider.acquire_lease(
        ContentLeaseRecord(
            lease_id="lease:expired",
            owner="worker",
            targets=(_object_target(reference),),
            expires_at=datetime.now(UTC) - timedelta(seconds=1),
        )
    )
    gaps: list[str] = []
    assert reference.sha256 in walked(provider, retention_gaps=gaps)
    assert any("expired without release" in gap for gap in gaps)
    provider.release_lease("lease:expired")
    assert reference.sha256 not in walked(provider)


def test_incomplete_migration_root_is_a_gap_in_the_evidence(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    migrating = provider.store_object(b"migrating")
    provider.register_root(
        ContentRootRecord(
            root_id="migration:legacy-custody",
            root_kind="migration",
            targets=(_object_target(migrating),),
        )
    )

    gaps: list[str] = []
    assert migrating.sha256 in walked(provider, retention_gaps=gaps)
    assert any("migration:legacy-custody is still open" in gap for gap in gaps)


def test_remote_cache_is_not_an_authority_for_a_root(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"scientific-evidence")
    with pytest.raises(ContentRetentionError, match="non-authoritative"):
        provider.register_root(
            ContentRootRecord(
                root_id="remote-copy",
                domain="remote-attempt-cache",
                root_kind="logical-ref",
                targets=(_object_target(reference),),
            )
        )
    assert reference.sha256 not in walked(provider)
