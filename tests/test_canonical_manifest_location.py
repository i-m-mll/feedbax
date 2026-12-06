"""Managed Train and Evaluate manifests reopen where readers look for them."""

from pathlib import Path

import pytest

from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.contracts.manifest import (
    EvaluationRunManifest,
    TrainingRunManifest,
    canonical_manifest_path,
    load_manifest,
)
from feedbax.persistence.manifest_index import write_manifest


@pytest.mark.parametrize("kind", ["training", "evaluation"])
def test_written_manifests_reopen_at_their_canonical_location(tmp_path: Path, kind):
    if kind == "training":
        manifest = TrainingRunManifest(id="canonical-train", status="completed")
    else:
        manifest = EvaluationRunManifest(
            id="canonical-evaluate", status="completed", request=ImmutableArtifactBlobProvider(tmp_path).store_object(b"{}"),
        )
    written = write_manifest(manifest, root=tmp_path, index=False)
    assert canonical_manifest_path(manifest.kind, manifest.id, root=tmp_path) == written
    reopened = load_manifest(written)
    assert reopened.id == manifest.id
    assert reopened.kind == manifest.kind
