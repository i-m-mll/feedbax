"""Managed Train and Evaluate manifests have exact canonical locations."""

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


@pytest.mark.parametrize(
    ("kind", "relative_path"),
    [
        (
            "training",
            Path("manifests/training_runs/canonical-train.json"),
        ),
        (
            "evaluation",
            Path("manifests/evaluation_runs/canonical-evaluate.json"),
        ),
    ],
    ids=["training", "evaluation"],
)
def test_written_manifests_reopen_at_their_canonical_location(tmp_path: Path, kind, relative_path):
    if kind == "training":
        manifest = TrainingRunManifest(id="canonical-train", status="completed")
    else:
        manifest = EvaluationRunManifest(
            id="canonical-evaluate", status="completed", request=ImmutableArtifactBlobProvider(tmp_path).store_object(b"{}"),
        )
    written = write_manifest(manifest, root=tmp_path, index=False)
    assert written == tmp_path / relative_path
    assert canonical_manifest_path(manifest.kind, manifest.id, root=tmp_path) == written
    reopened = load_manifest(written)
    assert reopened.id == manifest.id
    assert reopened.kind == manifest.kind
