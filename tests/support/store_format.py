"""Stating a format in a Store's ``store.json``."""

from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider


def store_document(store: ImmutableArtifactBlobProvider, document: dict) -> None:
    (store.root / "store.json").write_bytes(artifact_custody._encode_store_document(document))
