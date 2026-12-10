from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from feedbax.contracts.artifact_custody import (
    ContentHoldRecord,
    ContentLeaseRecord,
    ContentRetentionTarget,
    ContentRootRecord,
)
from feedbax.persistence import ContentRetentionError, ImmutableArtifactBlobProvider
from tests.support.store_walk import walked


pytestmark = pytest.mark.feedbax_contract


def _object_target(reference) -> ContentRetentionTarget:
    return ContentRetentionTarget(ref_kind="object", object=reference)


def test_tree_root_holds_its_full_closure_and_nothing_else(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "one").write_bytes(b"one")
    (source / "two").write_bytes(b"two")
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    tree_ref = provider.ingest_tree(source)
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


def test_release_on_expiry_lease_stops_holding_but_an_explicit_hold_wins(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"bounded-intermediate")
    target = _object_target(reference)
    now = datetime.now(UTC)
    provider.acquire_lease(
        ContentLeaseRecord(
            lease_id="lease:bounded",
            owner="evaluation",
            targets=(target,),
            expires_at=now - timedelta(seconds=1),
            expiry_disposition="release",
        )
    )
    provider.place_hold(
        ContentHoldRecord(
            hold_id="hold:review",
            hold_kind="scientific",
            reason="review is incomplete",
            targets=(target,),
        )
    )

    assert reference.sha256 in walked(provider, now=now)
    provider.release_hold("hold:review")
    assert reference.sha256 not in walked(provider, now=now)


def test_scheduled_release_is_idempotent_and_cannot_be_extended_by_retry(
    tmp_path: Path,
) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"retry-stable")
    now = datetime.now(UTC)
    provider.acquire_lease(
        ContentLeaseRecord(
            lease_id="lease:retry",
            owner="evaluation",
            targets=(_object_target(reference),),
            expires_at=now + timedelta(hours=1),
        )
    )
    first = provider.schedule_lease_release("lease:retry", expires_at=now + timedelta(minutes=5))
    retried = provider.schedule_lease_release("lease:retry", expires_at=now + timedelta(hours=2))
    reacquired = provider.acquire_lease(
        ContentLeaseRecord(
            lease_id="lease:retry",
            owner="evaluation",
            targets=(_object_target(reference),),
            expires_at=now + timedelta(hours=3),
        )
    )

    assert retried == first
    assert reacquired == first
    assert first.expiry_disposition == "release"


def test_nonterminal_restartable_run_requires_durable_terminal_release(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"checkpoint")
    provider.register_root(
        ContentRootRecord(
            root_id="run:one",
            root_kind="run",
            targets=(_object_target(reference),),
            nonterminal=True,
            restartable=True,
        )
    )
    with pytest.raises(ContentRetentionError, match="cannot be released"):
        provider.release_root("run:one")
    gaps: list[str] = []
    assert reference.sha256 in walked(provider, retention_gaps=gaps)
    assert any("run:one is still open" in gap for gap in gaps)
    provider.set_run_state("run:one", nonterminal=False, restartable=False)
    provider.release_root("run:one")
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


def test_holds_and_remote_cache_non_authority_are_explicit(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "store")
    reference = provider.store_object(b"scientific-evidence")
    provider.place_hold(
        ContentHoldRecord(
            hold_id="hold:science",
            hold_kind="scientific",
            reason="awaiting owner disposition",
            targets=(_object_target(reference),),
        )
    )
    with pytest.raises(ContentRetentionError, match="non-authoritative"):
        provider.register_root(
            ContentRootRecord(
                root_id="remote-copy",
                domain="remote-attempt-cache",
                root_kind="logical-ref",
                targets=(_object_target(reference),),
            )
        )
    assert reference.sha256 in walked(provider)
