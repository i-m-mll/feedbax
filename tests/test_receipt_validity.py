from datetime import UTC, datetime, timedelta
import os
from pathlib import Path

import numpy as np

from feedbax.contracts.code_validity import AttemptProvenance, CodeTrace, FileSnapshot, ReceiptEvidence, RegistryBinding, SourcePath, SourceSnapshot
from feedbax.contracts.receipt_validity import FileDifference, RegistryDifference
from feedbax.contracts.dataset import DATASET_MEDIA_TYPE
from feedbax.contracts.effective_success import Product
from feedbax.dataset import Dataset, Variable
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evidence import trace_files
from feedbax.validity.admission import decide_validity, observe_files, observe_notice
from feedbax.validity.environment import read_environment
from feedbax.validity.light_products import light_product_matches
from feedbax.validity.project_admission import is_quick
from feedbax.validity.source import SourceCatalog
from scripts.proofs.effective_binding_witness import prepare


def _observe(
    project: Path, store: ImmutableArtifactBlobProvider, trace: CodeTrace, environment: dict[str, str],
):
    return observe_notice(
        [trace], catalog=SourceCatalog({"project": project}), registry={},
        environment=environment, read_object=store.get_object,
    )


def test_atomic_lock_replacement_changes_observed_environment_with_equal_size_and_mtime(tmp_path):
    path = tmp_path / "uv.lock"
    path.write_text('[[package]]\nname = "numpy"\nversion = "1.0"\n')
    observed = read_environment(tmp_path, installed={})
    original = path.stat()

    replacement = tmp_path / "next.lock"
    replacement.write_text('[[package]]\nname = "numpy"\nversion = "2.0"\n')
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    replacement.replace(path)

    current = read_environment(tmp_path, installed={})
    assert observed.versions == {"numpy": "1.0"}
    assert current.versions == {"numpy": "2.0"}
    assert current.lock_sha256 != observed.lock_sha256


def test_code_registry_and_environment_differences_are_a_notice_and_only_evidence_puts_a_result_out_of_date(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    before = RegistryBinding(
        family="operation", requested_key="example.analysis", key="example.analysis",
        distribution="example", version="1", module="example.analysis", qualified_name="exact",
    )
    after = before.model_copy(update={"qualified_name": "revised"})
    driver = SourcePath(scope="project", path="driver.py")
    (tmp_path / "driver.py").write_text("def drive(): return 2\n")
    archive = SourceSnapshot(path=driver, content=store.store_object(b"def drive(): return 1\n"), entered=("drive",))
    trace = CodeTrace(sources=(archive,), registry=(before,), files=(), environment={"jax": "0.7.2"}, indeterminate=())
    catalog = SourceCatalog({"project": tmp_path})
    notice = observe_notice(
        (trace,), catalog=catalog,
        registry={(after.family, after.requested_key): after}, environment={"jax": "0.8.3"}, read_object=store.get_object,
    )
    files = observe_files(trace_files(trace), catalog=catalog)
    assert notice is not None
    assert RegistryDifference(before=before, after=after) in notice.code
    assert {difference.path for difference in notice.code if difference.kind == "source"} == {driver}
    assert [change.distribution for change in notice.environment] == ["jax"]
    receipt = store.store_object(b"receipt")

    made_otherwise = decide_validity(receipt, form_differences=(), file_differences=files)
    assert (made_otherwise.state, made_otherwise.reasons) == ("current", ())

    changed = FileDifference(path=SourcePath(scope="project", path="data.csv"), before="0" * 64, after="1" * 64)
    stale = decide_validity(receipt, form_differences=(), file_differences=(changed,))
    assert (stale.state, stale.reasons) == ("stale", (changed,))


def test_an_unsettled_data_read_puts_a_result_out_of_date_and_an_unsettled_import_is_a_notice(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    source = SourcePath(scope="project", path="interrupted-import.py")
    data = SourcePath(scope="project", path="interrupted-read.csv")
    trace = CodeTrace(
        sources=(), registry=(), files=(), environment={}, indeterminate=(source,), indeterminate_files=(data,),
    )
    catalog = SourceCatalog({"project": tmp_path})
    notice = observe_notice((trace,), catalog=catalog, registry={}, environment={}, read_object=store.get_object)
    result = decide_validity(store.store_object(b"receipt"), form_differences=(), file_differences=observe_files(trace_files(trace), catalog=catalog))
    assert result.state == "stale"
    (reason,) = result.reasons
    assert (reason.kind, reason.path, reason.status) == ("file", data, "indeterminate")
    assert notice is not None and {difference.path for difference in notice.outside_computation} == {source}


def test_a_changed_file_inside_feedbax_is_a_code_notice_and_a_changed_project_file_is_evidence(tmp_path):
    """Caught: a Feedbax install changed a schema file the worker read, which put every result out of date (3d0068d)."""
    for scope in ("feedbax", "project"):
        (tmp_path / scope).mkdir()
        (tmp_path / scope / "table.json").write_text(f"{scope} now\n")
    packaged = SourcePath(scope="feedbax", path="table.json")
    authored = SourcePath(scope="project", path="table.json")
    trace = CodeTrace(
        sources=(), registry=(), environment={}, indeterminate=(),
        files=(FileSnapshot(path=packaged, sha256="0" * 64), FileSnapshot(path=authored, sha256="1" * 64)),
    )
    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    receipt = store.store_object(b"receipt")
    catalog = SourceCatalog({scope: tmp_path / scope for scope in ("feedbax", "project")})

    def validity(trace: CodeTrace):
        return decide_validity(receipt, form_differences=(), file_differences=observe_files(trace_files(trace), catalog=catalog))

    both = validity(trace)
    assert (both.state, [reason.path for reason in both.reasons]) == ("stale", [authored])
    notice = observe_notice((trace,), catalog=catalog, registry={}, environment={}, read_object=store.get_object)
    assert notice is not None and [difference.path for difference in notice.code] == [packaged]
    assert validity(trace.model_copy(update={"files": trace.files[:1]})).state == "current"


def test_quick_replay_tolerates_float_rounding_but_preserves_labels_and_zero(tmp_path):
    store = ImmutableArtifactBlobProvider(tmp_path / "store")

    def product(values, *, labels=("early", "late")):
        dataset = Dataset.from_arrays(
            {"loss": Variable(np.array(values, dtype=np.float32), ("time",))},
            coords={"time": Variable(np.array(labels), ("time",))},
        )
        ref = publish_dataset(store, dataset)
        content = ref.content.model_copy(update={"media_type": DATASET_MEDIA_TYPE})
        return Product(name="metrics", content=content, descriptor={
            "descriptor_sha256": ref.descriptor_sha256,
        })

    retained = product((0, 1))
    last_bit = product((0, np.nextafter(np.float32(1), np.float32(2))))
    assert retained.content.sha256 != last_bit.content.sha256
    assert light_product_matches(store, retained, last_bit)
    assert not light_product_matches(store, retained, product((1e-12, 1)))
    assert not light_product_matches(store, retained, product((0, 1.00001)))
    assert not light_product_matches(store, retained, product((0, 1), labels=("late", "early")))


def test_an_expensive_prefix_cannot_make_a_short_resume_eligible_for_automatic_run(tmp_path):
    from feedbax.persistence.evidence import store_execution_evidence

    store = ImmutableArtifactBlobProvider(tmp_path / "store")
    case = prepare(store, b'{"kind":"test","id":"producer"}', b'{"kind":"test","id":"analysis"}')
    started = datetime(2026, 1, 1, tzinfo=UTC)
    trace = CodeTrace(sources=(), registry=(), files=(), environment={}, indeterminate=())
    suffix = AttemptProvenance(
        feedbax_commit="witness", feedbax_dirty=False, lock_sha256=None, platform="cpu",
        started_at=started + timedelta(seconds=4), ended_at=started + timedelta(seconds=5),
    )
    before = ReceiptEvidence(
        attempt="earlier", trace=trace, provenance=suffix.model_copy(update={
            "started_at": started, "ended_at": started + timedelta(seconds=3),
        }),
    )
    attempt = case.original.receipt.attempt
    evidence = ReceiptEvidence(attempt=attempt, trace=trace, provenance=suffix)
    initial = case.original.receipt.model_copy(update={"evidence": store_execution_evidence(store, evidence)})
    view = SuccessView(store)
    assert is_quick(initial, timedelta(seconds=2), view)
    prefix = store_execution_evidence(store, before)
    resumed_evidence = evidence.model_copy(update={"trace": trace.model_copy(update={"prefixes": (prefix,)})})
    resumed = initial.model_copy(update={"evidence": store_execution_evidence(store, resumed_evidence)})
    assert not is_quick(resumed, timedelta(seconds=2), view)
    assert is_quick(resumed, timedelta(seconds=4), view)
