"""SQLite indexing for Feedbax manifest files."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from feedbax._atomic import write_bytes_atomic
from feedbax.contracts.base import (
    ArtifactRef,
    default_manifest_root,
)
from feedbax.contracts.manifest import (
    AnyManifest,
    EvaluationRunManifest,
    _manifest_dir,
    _safe_manifest_filename,
    normalize_manifest_spec_payloads,
    BaseManifest,
    load_manifest,
)


def default_index_path(root: Path | str | None = None) -> Path:
    root_path = Path(root) if root is not None else default_manifest_root()
    return root_path / "index" / "feedbax.sqlite"


def connect_index(path: Path | str) -> sqlite3.Connection:
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        ensure_schema(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    if conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
        return
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
            return
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS manifests (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                provider_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT,
                path TEXT NOT NULL,
                source_repo TEXT,
                source_branch TEXT,
                source_commit TEXT,
                dirty INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                manifest_id TEXT NOT NULL,
                role TEXT NOT NULL,
                logical_name TEXT NOT NULL,
                artifact_id TEXT,
                sha256 TEXT,
                media_type TEXT NOT NULL,
                size_bytes INTEGER,
                storage_backend TEXT NOT NULL,
                uri TEXT,
                PRIMARY KEY (manifest_id, role, logical_name, artifact_id, uri),
                FOREIGN KEY (manifest_id) REFERENCES manifests(id) ON DELETE CASCADE
            )
            """
        )
        # Older releases still write this derived table when sharing the index.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lineage_edges (
                child_id TEXT NOT NULL,
                parent_kind TEXT NOT NULL,
                parent_id TEXT NOT NULL,
                role TEXT,
                PRIMARY KEY (child_id, parent_kind, parent_id, role),
                FOREIGN KEY (child_id) REFERENCES manifests(id) ON DELETE CASCADE
            )
            """
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(manifests)")}
        if "payload_json" in columns:
            conn.execute("ALTER TABLE manifests DROP COLUMN payload_json")
        conn.execute("PRAGMA user_version = 2")


def _artifact_tuple(manifest_id: str, artifact: ArtifactRef) -> tuple:
    return (
        manifest_id,
        artifact.role,
        artifact.logical_name,
        artifact.artifact_id,
        artifact.sha256,
        artifact.media_type,
        artifact.size_bytes,
        artifact.storage_backend,
        artifact.uri,
    )


def index_manifest(
    conn: sqlite3.Connection,
    manifest: BaseManifest,
    *,
    path: Path | str,
) -> None:
    """Update one manifest projection in the caller's transaction."""
    path = _relative_locator(path)
    prov = manifest.provenance
    conn.execute(
        """
        INSERT OR REPLACE INTO manifests (
            id, kind, schema_version, provider_version, created_at, status, path,
            source_repo, source_branch, source_commit, dirty
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            manifest.id,
            manifest.kind,
            manifest.schema_version,
            manifest.provider_version,
            manifest.created_at.isoformat(),
            manifest.status,
            str(path),
            prov.source_repo,
            prov.source_branch,
            prov.source_commit,
            int(prov.dirty) if prov.dirty is not None else None,
        ),
    )
    conn.execute("DELETE FROM artifacts WHERE manifest_id = ?", (manifest.id,))
    conn.executemany(
        """
        INSERT OR REPLACE INTO artifacts (
            manifest_id, role, logical_name, artifact_id, sha256, media_type,
            size_bytes, storage_backend, uri
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [_artifact_tuple(manifest.id, artifact) for artifact in manifest.artifacts],
    )


def index_manifest_file(
    manifest_path: Path | str,
    *,
    root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> None:
    root_path = Path(root) if root is not None else default_manifest_root()
    path = Path(manifest_path).resolve()
    conn_path = Path(db_path) if db_path is not None else default_index_path(root_path)
    with closing(connect_index(conn_path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        index_manifest(conn, load_manifest(path), path=path.relative_to(root_path.resolve()))


def _relative_locator(path: Path | str) -> Path:
    locator = Path(path)
    if locator.is_absolute() or not locator.parts or ".." in locator.parts:
        raise ValueError("Manifest index location must be relative to its Store root")
    return locator


def write_manifest(
    manifest: AnyManifest,
    *,
    root: Path | str | None = None,
    index: bool = True,
) -> Path:
    """Write a manifest to the local manifest layout and optionally index it."""
    manifest = normalize_manifest_spec_payloads(manifest)
    root_path = Path(root) if root is not None else default_manifest_root()
    manifest_dir = _manifest_dir(root_path, manifest.kind)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / _safe_manifest_filename(manifest.id)
    serialized = (
        manifest.model_dump_json(exclude_none=True)
        if isinstance(manifest, EvaluationRunManifest)
        else manifest.model_dump_json(indent=2, exclude_none=True)
    )
    write_bytes_atomic(path, (serialized + "\n").encode("utf-8"), mode=0o666)
    if index:
        from feedbax.persistence.manifest_index import index_manifest_file

        index_manifest_file(path, root=root_path)
    return path
