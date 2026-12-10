from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tests.support.object_memo import forget_read_objects
from tests.support.store_damage import writable_store_object
from feedbax.persistence.content_retention import _inventory_stats, _read_index
from tests.support.store_walk import walked

import pytest

import feedbax.persistence.artifact_custody as custody_module
from feedbax.contracts.artifact_custody import (
    ContentBinding,
    ContentObjectRef,
    ContentManifestConflictError,
    ContentTree,
    ContentTreeFile,
)
from feedbax.persistence import (
    ArtifactBlobContainmentError,
    ArtifactBlobIntegrityError,
    ArtifactBlobReferenceError,
    ImmutableArtifactBlobProvider,
)
from feedbax.persistence.artifact_custody import (
    ImmutableArtifactBlobProvider as CanonicalProvider,
)


pytestmark = pytest.mark.feedbax_contract

def _artifact_path(root: Path, digest: str) -> Path:
    return root / "artifacts" / "sha256" / digest[:2] / digest


def test_role_free_objects_trees_and_bindings_share_one_canonical_identity(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    (source / "empty").mkdir(parents=True)
    (source / "nested").mkdir()
    (source / "nested" / "café.json").write_bytes(b'{"exact":true}\n')
    (source / "alias.bin").write_bytes(b'{"exact":true}\n')
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")

    first = provider.ingest_tree(source)
    second = provider.ingest_tree(source)
    training = ContentBinding(binding_name="training", root_kind="manifest-store", tree=first)
    paired = ContentBinding(
        binding_name="paired_trial_bank",
        root_kind="checkpoint-custody",
        tree=second,
    )

    assert first == second
    assert first.tree_id == (
        "content-tree://sha256/cade7b1d9cbfdc642e770d43cc038109e29e8295ad6dfb7688105c05295057d2"
    )
    assert first.model_dump(mode="json") == {"descriptor": [first.descriptor.sha256, 366]}
    assert training.tree.tree_id == paired.tree.tree_id
    tree = provider.get_tree(first)
    assert tree.directories == ("empty", "nested")
    assert tree.files[0].object == tree.files[1].object
    assert provider.get_object(tree.files[0].object) == b'{"exact":true}\n'
    object_files = [
        path for path in (provider.root / "artifacts" / "sha256").rglob("*") if path.is_file()
    ]
    assert len(object_files) == 2  # one payload object plus one tree descriptor object


def test_rooted_tree_publication_reuses_objects_and_commits_one_complete_root(
    tmp_path: Path,
) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    reused = provider.store_object(b"same bytes")
    source = tmp_path / "source.json"
    source.write_bytes(b'{"complete":true}\n')

    tree_ref, root = provider.publish_rooted_tree(
        {
            "blobs/reused.pkl": reused,
            "latest.json": source,
        },
        root_id="checkpoint:one",
        root_kind="logical-ref",
    )

    tree = provider.get_tree(tree_ref)
    by_path = {member.relative_path: member.object for member in tree.files}
    assert tree.directories == ("blobs",)
    assert by_path["blobs/reused.pkl"] == reused
    assert provider.get_object(by_path["latest.json"]) == source.read_bytes()
    assert [record.root_id for record in _read_index(provider).roots] == [root.root_id]
    assert walked(provider) == set(_inventory_stats(provider)[0])


def test_invalid_rooted_tree_publication_leaves_no_partial_root(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    valid = tmp_path / "valid"
    valid.write_bytes(b"stored but never rooted")
    missing = tmp_path / "missing"

    with pytest.raises(ArtifactBlobContainmentError):
        provider.publish_rooted_tree(
            {"a": valid, "b": missing},
            root_id="checkpoint:invalid",
            root_kind="logical-ref",
        )

    assert _read_index(provider).roots == ()


def test_concurrent_content_and_manifest_writers_converge_or_conflict(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    data = b"concurrent canonical object"
    with ThreadPoolExecutor(max_workers=16) as executor:
        refs = list(executor.map(lambda _index: provider.store_object(data), range(16)))
    assert len({ref.object_id for ref in refs}) == 1
    assert provider.get_object(refs[0]) == data

    first_bytes = b'{"kind":"TrainingRunManifest","id":"run:one","v":1}\n'
    second_bytes = b'{"kind":"TrainingRunManifest","id":"run:one","v":2}\n'
    first = provider.bind_manifest("TrainingRunManifest", "run:one", first_bytes)
    assert provider.resolve_manifest(first.kind, first.id) == (first, first_bytes)
    assert provider.bind_manifest(first.kind, first.id, first_bytes) == first
    with pytest.raises(ContentManifestConflictError, match="already pinned"):
        provider.bind_manifest(first.kind, first.id, second_bytes)


def test_content_tree_rejects_links_and_portable_name_collisions(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    symlink_root = tmp_path / "symlink"
    symlink_root.mkdir()
    target = tmp_path / "target"
    target.write_bytes(b"target")
    (symlink_root / "link").symlink_to(target)
    with pytest.raises(ArtifactBlobContainmentError):
        provider.ingest_tree(symlink_root)

    hardlink_root = tmp_path / "hardlink"
    hardlink_root.mkdir()
    original = hardlink_root / "one"
    original.write_bytes(b"same inode")
    os.link(original, hardlink_root / "two")
    with pytest.raises(ArtifactBlobContainmentError, match="hard link"):
        provider.ingest_tree(hardlink_root)

    object_ref = provider.store_object(b"collision")
    with pytest.raises(ValueError, match="collide"):
        ContentTree(
            files=(
                ContentTreeFile(relative_path="Name", object=object_ref),
                ContentTreeFile(relative_path="name", object=object_ref),
            )
        )
    with pytest.raises(ValueError, match="lacks explicit parent directory"):
        ContentTree(files=(ContentTreeFile(relative_path="nested/value", object=object_ref),))
    with pytest.raises(ValueError, match="collide"):
        ContentTree(
            directories=("data",),
            files=(
                ContentTreeFile(relative_path="Data", object=object_ref),
                ContentTreeFile(relative_path="data/value", object=object_ref),
            ),
        )
    with pytest.raises(ValueError, match="collide"):
        ContentTree(directories=("data",), files=(ContentTreeFile(relative_path="data", object=object_ref),))



def test_store_round_trips_exact_bytes_at_the_suffixless_path(tmp_path: Path) -> None:
    data = b'\x00\xffbinary\x00{"z": 1, "a": [3, 2, 1]}  \n'
    root = tmp_path / "custody"
    provider = ImmutableArtifactBlobProvider(root)
    ref = provider.store_object(data)
    digest = hashlib.sha256(data).hexdigest()
    canonical_path = _artifact_path(root, digest)

    assert (ref.sha256, ref.size_bytes) == (digest, len(data))
    assert provider.object_path(ref) == canonical_path
    assert canonical_path.read_bytes() == data
    assert set(path for path in root.rglob("*") if path.is_file()) == {
        root / ".content-store.lock",
        canonical_path,
    }
    assert provider.get_object(ref) == data
    assert provider.get_object(ref.object_id, size_bytes=len(data)) == data


def test_repeated_store_has_stable_identity_and_does_not_rewrite(tmp_path: Path) -> None:
    data = b"stored exactly once"
    root = tmp_path / "custody"
    provider = ImmutableArtifactBlobProvider(root)
    first = provider.store_object(data)
    path = _artifact_path(root, first.sha256)
    first_stat = path.stat()

    second = provider.store_object(data)
    second_stat = path.stat()

    assert second == first
    assert second_stat.st_ino == first_stat.st_ino
    assert second_stat.st_mtime_ns == first_stat.st_mtime_ns
    assert path.read_bytes() == data


def test_public_imports_do_not_load_web_package(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from feedbax.persistence import ImmutableArtifactBlobProvider; "
                "from feedbax.persistence.artifact_custody import ArtifactBlobIntegrityError; "
                "assert ImmutableArtifactBlobProvider; "
                "assert ArtifactBlobIntegrityError; "
                "assert not any(n == 'feedbax.web' or n.startswith('feedbax.web.') "
                "for n in sys.modules)"
            ),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert CanonicalProvider is ImmutableArtifactBlobProvider


@pytest.mark.parametrize(
    "explicit_root",
    [
        None,
        "",
        "relative/custody",
        "~/custody",
        "$FEEDBAX_CUSTODY/custody",
        "/tmp/../custody",
        "/tmp/custody\0escape",
    ],
)
def test_provider_rejects_ambient_or_unsafe_roots(explicit_root: str | None) -> None:
    with pytest.raises(ArtifactBlobReferenceError):
        ImmutableArtifactBlobProvider(explicit_root)  # type: ignore[arg-type]


def test_provider_canonicalizes_explicit_macos_alias_root() -> None:
    alias_root = Path("/tmp")
    if not alias_root.is_symlink():
        pytest.skip("platform has no canonical /tmp symlink alias")

    provider = ImmutableArtifactBlobProvider(alias_root / "feedbax-custody")

    assert provider.root == alias_root.resolve() / "feedbax-custody"


def test_provider_rejects_arbitrary_explicit_root_symlink(tmp_path: Path) -> None:
    target = tmp_path / "attacker-selected-target"
    target.mkdir()
    root_alias = tmp_path / "custody-alias"
    root_alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ArtifactBlobContainmentError):
        ImmutableArtifactBlobProvider(root_alias)

    assert list(target.iterdir()) == []



@pytest.mark.parametrize(
    "object_id",
    [
        "",
        "/tmp/blob",
        "file:///tmp/blob",
        "artifact://sha256/" + "a" * 64,
        "content-object://other/" + "a" * 64,
        "content-object://sha256/abc",
        "content-object://sha256/" + "g" * 64,
        "content-object://sha256/" + "A" * 64,
        "content-object://sha256/" + "a" * 64 + ".json",
        "content-object://sha256/" + "a" * 64 + "/extra",
        "content-object://sha256/" + "a" * 62 + "/..",
        "content-object://sha256/" + "a" * 64 + "?download=1",
        "content-object://sha256/" + "%61" * 64,
    ],
)
def test_malformed_object_ids_are_rejected(tmp_path: Path, object_id: str) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")

    with pytest.raises(ArtifactBlobReferenceError):
        provider.get_object(object_id, size_bytes=0)


def test_raw_id_requires_valid_size_and_ref_override_must_agree(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    data = b"size-bound"
    ref = provider.store_object(data)

    with pytest.raises(ArtifactBlobReferenceError, match="required"):
        provider.get_object(ref.object_id)
    with pytest.raises(ArtifactBlobReferenceError):
        provider.get_object(ref.object_id, size_bytes=-1)
    with pytest.raises(ArtifactBlobReferenceError):
        provider.get_object(ref.object_id, size_bytes=True)
    with pytest.raises(ArtifactBlobReferenceError, match="does not match"):
        provider.get_object(ref, size_bytes=len(data) + 1)


def test_missing_object_is_rejected(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")

    with pytest.raises(FileNotFoundError, match="missing"):
        provider.get_object("content-object://sha256/" + "a" * 64, size_bytes=1)


@pytest.mark.parametrize("tampered", [b"VWXYZ", b"abc", b"abcdefgh"])
def test_hash_truncation_and_extension_tampering_are_rejected(
    tmp_path: Path,
    tampered: bytes,
) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / tampered.hex())
    ref = provider.store_object(b"abcde")
    path = provider.object_path(ref)
    assert not path.stat().st_mode & 0o222
    with writable_store_object(path):
        path.write_bytes(tampered)

    with pytest.raises(ArtifactBlobIntegrityError):
        provider.get_object(ref)


def test_verified_publication_replaces_corrupt_canonical_blob(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    intended = b"right"
    digest = hashlib.sha256(intended).hexdigest()
    path = _artifact_path(provider.root, digest)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong")

    old_inode = path.stat().st_ino
    assert provider.store_object(intended).sha256 == digest
    assert path.read_bytes() == intended
    assert path.stat().st_ino != old_inode


def test_repair_keeps_damage_until_the_verified_object_commits(tmp_path, monkeypatch):
    from feedbax.persistence.store_damage import KnownDamage, observe_failure, occurrence, read_damage

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    another = ImmutableArtifactBlobProvider(tmp_path / "another")
    data = b"retained bytes"
    ref = store.store_object(data)
    assert another.store_object(data) == ref
    with writable_store_object(store.object_path(ref)) as path:
        path.write_bytes(b"x" * len(data))
    old_occurrence = occurrence(store, ref)
    with pytest.raises(ArtifactBlobIntegrityError) as detected:
        store.verify_object(ref)
    assert read_damage(another, ref.sha256) is None
    observation = read_damage(store, ref.sha256)
    assert observation.found_sha256 == hashlib.sha256(b"x" * len(data)).hexdigest()
    assert observation.found_size == len(data)
    with pytest.raises(KnownDamage):
        store.get_object(ref)

    original_replace = os.replace

    def fail_install(source, destination, **kwargs):
        if destination == ref.sha256:
            raise OSError("interrupt before replacement")
        return original_replace(source, destination, **kwargs)

    with monkeypatch.context() as probe:
        probe.setattr(os, "replace", fail_install)
        with pytest.raises(OSError, match="interrupt before replacement"):
            store.store_object(data)
    assert store.object_path(ref).read_bytes() == b"x" * len(data)
    assert read_damage(store, ref.sha256) is not None

    def fail_clear(*args):
        raise OSError("interrupt before clearing observation")

    with monkeypatch.context() as probe:
        probe.setattr(custody_module, "clear_damage", fail_clear)
        with pytest.raises(OSError, match="interrupt before clearing"):
            store.store_object(data)
    assert store.object_path(ref).read_bytes() == data
    assert read_damage(store, ref.sha256) is not None
    assert store.store_object(data) == ref
    observe_failure(store, ref, old_occurrence, detected.value, verifier="stale reader")
    assert read_damage(store, ref.sha256) is None


def test_shared_writer_parent_swap_cannot_write_outside_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "custody"
    outside = tmp_path / "outside"
    outside.mkdir()
    data = b"race-safe"
    digest = hashlib.sha256(data).hexdigest()
    canonical_parent = root / "artifacts" / "sha256" / digest[:2]
    moved_parent = tmp_path / "pinned-original-parent"
    original_link = custody_module._publish_materialized_file_no_replace
    swapped = False

    def swap_parent_then_link(
        temporary_name: str,
        final_name: str,
        *,
        temporary_parent_descriptor: int,
        parent_descriptor: int,
    ) -> None:
        nonlocal swapped
        canonical_parent.rename(moved_parent)
        canonical_parent.symlink_to(outside, target_is_directory=True)
        swapped = True
        original_link(
            temporary_name,
            final_name,
            temporary_parent_descriptor=temporary_parent_descriptor,
            parent_descriptor=parent_descriptor,
        )

    monkeypatch.setattr(
        custody_module, "_publish_materialized_file_no_replace", swap_parent_then_link
    )

    with pytest.raises(ArtifactBlobContainmentError, match="identity changed"):
        ImmutableArtifactBlobProvider(root).store_object(data)

    assert swapped
    assert not (outside / digest).exists()
    assert (moved_parent / digest).read_bytes() == data


def test_shared_writer_never_cleanup_deletes_late_foreign_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "custody"
    data = b"owned-complete-bytes"
    foreign = b"foreign-replacement-must-survive"
    digest = hashlib.sha256(data).hexdigest()
    canonical_path = _artifact_path(root, digest)
    original_recheck = custody_module._recheck_directory_chain

    def replace_after_verification(records: object) -> None:
        original_recheck(records)  # type: ignore[arg-type]
        canonical_path.unlink()
        canonical_path.write_bytes(foreign)
        raise ArtifactBlobContainmentError("forced failure after foreign replacement")

    monkeypatch.setattr(
        custody_module,
        "_recheck_directory_chain",
        replace_after_verification,
    )

    with pytest.raises(ArtifactBlobContainmentError, match="forced failure"):
        ImmutableArtifactBlobProvider(root).store_object(data)

    assert canonical_path.read_bytes() == foreign
    assert not list(canonical_path.parent.glob(".feedbax-artifact-*.tmp"))


def test_shared_writer_is_atomic_and_idempotent_under_concurrent_calls(tmp_path: Path) -> None:
    root = tmp_path / "custody"
    data = b"concurrent exact bytes"

    def store_once(index: int) -> ContentObjectRef:
        return ImmutableArtifactBlobProvider(root).store_object(data)

    with ThreadPoolExecutor(max_workers=8) as executor:
        refs = list(executor.map(store_once, range(16)))

    digest = hashlib.sha256(data).hexdigest()
    canonical_path = _artifact_path(root, digest)
    assert {ref.sha256 for ref in refs} == {digest}
    assert canonical_path.read_bytes() == data
    assert list(canonical_path.parent.glob(".feedbax-materialization-staging/*")) == []


def test_shared_writer_preserves_replaced_staging_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "custody"
    data = b"staging-container-race"
    digest = hashlib.sha256(data).hexdigest()
    canonical_parent = root / "artifacts" / "sha256" / digest[:2]
    staging_path = canonical_parent / ".feedbax-materialization-staging"
    moved_staging = tmp_path / "moved-blob-staging"
    original_link = custody_module._publish_materialized_file_no_replace
    foreign_identity: tuple[int, int] | None = None

    def replace_staging_then_link(
        temporary_name: str,
        final_name: str,
        *,
        temporary_parent_descriptor: int,
        parent_descriptor: int,
    ) -> None:
        nonlocal foreign_identity
        staging_path.rename(moved_staging)
        staging_path.mkdir(mode=0o700)
        foreign_stat = staging_path.stat()
        foreign_identity = (foreign_stat.st_dev, foreign_stat.st_ino)
        original_link(
            temporary_name,
            final_name,
            temporary_parent_descriptor=temporary_parent_descriptor,
            parent_descriptor=parent_descriptor,
        )

    monkeypatch.setattr(
        custody_module, "_publish_materialized_file_no_replace", replace_staging_then_link
    )

    ref = ImmutableArtifactBlobProvider(root).store_object(data)

    assert ref.sha256 == digest
    assert foreign_identity is not None
    surviving_stat = staging_path.stat()
    assert (surviving_stat.st_dev, surviving_stat.st_ino) == foreign_identity
    assert list(staging_path.iterdir()) == []
    assert list(moved_staging.iterdir()) == []


def test_shared_writer_suffix_works_through_trusted_darwin_var_alias(tmp_path: Path) -> None:
    if sys.platform != "darwin" or not Path("/var").is_symlink():
        pytest.skip("requires Darwin's canonical /var alias")
    canonical_prefix = "/private/var/"
    if not str(tmp_path).startswith(canonical_prefix):
        pytest.skip("pytest temporary root is not beneath /private/var")
    alias_root = Path("/var") / Path(str(tmp_path)[len(canonical_prefix) :]) / "suffix-root"
    data = b"suffix-compatible"

    provider = ImmutableArtifactBlobProvider(alias_root)
    ref = provider.store_object(data)

    digest = hashlib.sha256(data).hexdigest()
    assert ref.sha256 == digest
    assert provider.object_path(ref).read_bytes() == data
    assert (
        alias_root.resolve() / "artifacts" / "sha256" / digest[:2] / digest
    ).read_bytes() == data


def test_parent_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "custody"
    root.mkdir()
    data = b"outside"
    digest = hashlib.sha256(data).hexdigest()
    outside_artifacts = tmp_path / "outside-artifacts"
    outside_path = outside_artifacts / "sha256" / digest[:2] / digest
    outside_path.parent.mkdir(parents=True)
    outside_path.write_bytes(data)
    (root / "artifacts").symlink_to(outside_artifacts, target_is_directory=True)
    provider = ImmutableArtifactBlobProvider(root)

    with pytest.raises(ArtifactBlobContainmentError):
        provider.get_object(f"content-object://sha256/{digest}", size_bytes=len(data))


def test_canonical_file_symlink_is_rejected(tmp_path: Path) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    data = b"outside"
    digest = hashlib.sha256(data).hexdigest()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(data)
    path = _artifact_path(provider.root, digest)
    path.parent.mkdir(parents=True)
    path.symlink_to(outside)

    with pytest.raises(ArtifactBlobContainmentError):
        provider.get_object(f"content-object://sha256/{digest}", size_bytes=len(data))


def test_non_regular_blob_and_hardlink_alias_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_regular_provider = ImmutableArtifactBlobProvider(tmp_path / "non-regular")
    data = b"payload"
    digest = hashlib.sha256(data).hexdigest()
    directory_blob = _artifact_path(non_regular_provider.root, digest)
    directory_blob.mkdir(parents=True)
    with pytest.raises(ArtifactBlobIntegrityError, match="regular"):
        non_regular_provider.get_object(
            f"content-object://sha256/{digest}",
            size_bytes=len(data),
        )

    alias_provider = ImmutableArtifactBlobProvider(tmp_path / "hardlink")
    ref = alias_provider.store_object(data)
    forget_read_objects(monkeypatch)
    os.link(alias_provider.object_path(ref), tmp_path / "mutable-alias.bin")
    with pytest.raises(ArtifactBlobIntegrityError, match="hard-link"):
        alias_provider.get_object(ref)


def test_missing_descriptor_capability_fails_closed_with_public_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ImmutableArtifactBlobProvider(tmp_path / "custody")
    ref = provider.store_object(b"payload")
    forget_read_objects(monkeypatch)
    monkeypatch.setattr(custody_module.os, "O_NOFOLLOW", 0)

    with pytest.raises(ArtifactBlobContainmentError, match="no-follow"):
        provider.get_object(ref)
