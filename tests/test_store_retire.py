"""Retire chosen attempts from a Store written by the real writers, and leave it as it was before them."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

import pytest

from feedbax.persistence.liveness import Days, plan_collection
from feedbax.contracts.artifact_custody import ContentObjectRef, ContentRetentionTarget, ContentRootRecord
from feedbax.contracts.job_bindings import JobBinding
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project_sweep import Sweep, model_field_path
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.host.plan_history import plan_run_key
from feedbax.jobs import JobService
from feedbax.persistence import retirement
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider, content_object_relative_path
from feedbax.persistence.committed import CommittedResults, run_ref_name, run_value
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.receipt_summaries import scan_references
from feedbax.persistence.retirement import (
    PlanChanged, RetirementRefused, apply_retirement, finish_retirement, plan_retirement, select_attempts,
)
from feedbax.persistence.store_check import check_store
from feedbax.persistence.store_sync import sync_store
from feedbax.persistence.trash import Remover
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.commands import backend, command
from tests.support.host import job_row, token, wait_until, run_rows
from tests.support.project_analyze_plan import _project
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries, new_application_registry_bundle


@dataclass(frozen=True)
class Stores:
    """Copies of one Store at the stages of the module's runs, and the attempts of each run."""

    root: Path
    empty: Path
    base: Path
    full: Path
    rerun: Path
    base_attempts: tuple[str, ...]
    attempts: dict[str, str]
    """The project's attempts, by step: train, evaluate, analyze-0, analyze-1, render."""
    rerun_attempt: str
    since: float
    until: float
    host_db: Path
    plan: Path
    """A Store where one of two Train rows admitted under one plan ran."""
    plan_both: Path
    """The same Store after the other row ran too."""
    plan_attempts: tuple[str, str]


def _save(folders: ProjectFolderService, name: str, project, store: Path) -> Path:
    save_project(folders.root / name, project, store=str(store))
    return folders.root / name


def _copy(store: Path, to: Path) -> Path:
    shutil.copytree(store, to, symlinks=True)
    return to


def _run(jobs: JobService, host, folders, name: str, step: str, label: str) -> list[str]:
    plan = folders.read_plan(name, revision=None)
    row = next(row for row in plan.plan.rows if row.key.step == step)
    return [job["id"] for job in run_rows(jobs, folders, plan, (row.key,), name=label, again=(row.key,))]


@pytest.fixture(scope="module")
def stores(module_inline_host, tmp_path_factory) -> Stores:
    host = module_inline_host
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    root = tmp_path_factory.mktemp("retire")
    results = root / "results"
    folders = ProjectFolderService(root / "projects", application_registries())
    jobs = JobService(host, new_application_registry_bundle())
    ImmutableArtifactBlobProvider(results).store_id
    empty = _copy(results, root / "empty")

    base = _project()
    base.steps["train"].base.inline["training_config"]["n_batches"] = 3  # type: ignore[union-attr]
    _save(folders, "base", base, results)
    base_attempts = tuple(_run(jobs, host, folders, "base", "train", "base"))
    base_store = _copy(results, root / "base-store")

    since = time.time()
    _save(folders, "p", _project(), results)
    attempts = {"train": _run(jobs, host, folders, "p", "train", "train")[0]}
    attempts["evaluate"] = _run(jobs, host, folders, "p", "baseline", "evaluate")[0]
    light = _run(jobs, host, folders, "p", "analyze", "analyze")
    view = SuccessView(ImmutableArtifactBlobProvider(results))
    for job in light:
        request = view.read_attempt(job).receipt.request.id
        kind = request.partition(":")[0]
        attempts[f"{kind}-{sum(name.startswith(kind) for name in attempts)}"] = job
    until = time.time()
    full = _copy(results, root / "full")
    (rerun,) = _run(jobs, host, folders, "p", "baseline", "rerun")
    rerun_store = _copy(results, root / "rerun")
    plan_results = root / "plan-results"
    wide = _project()
    wide.steps["train"].base.inline["training_config"]["n_batches"] = 2  # type: ignore[union-attr]
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [],
        "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    wide.steps["train"].sweep = Sweep.model_validate({"axes": {"mass": {"values": {
        name: {"value": value, "patches": {mass: {"value": value}}} for name, value in (("nominal", 1), ("heavy", 2))
    }}}})
    _save(folders, "wide", wide, plan_results)
    plan = folders.read_plan("wide", revision=None)
    first, second = (row.key for row in plan.plan.rows if row.key.step == "train")
    # A Store written while admissions recorded every Train row's request in a plan root.
    plan_store = ImmutableArtifactBlobProvider(plan_results)
    plan_ref = plan_store.store_object(canonical_json_v2_bytes({
        "revision": plan.revision, "semantic_root": plan.semantic_root,
        "requests": {plan_run_key(run.key.variant, run.key.step, run.key.row): run.request_id for run in plan.plan.runs},
    }))
    plan_store.register_root(ContentRootRecord(
        root_id=f"studio-train-plan:{plan_ref.sha256}", root_kind="import",
        targets=(ContentRetentionTarget(ref_kind="object", object=plan_ref),),
    ))
    ran = []
    for key, stage in ((first, "plan"), (second, "plan-both")):
        (item,) = jobs.admit_plan(folders, plan, run_keys=(key,), token=token(stage)).items
        wait_until(lambda job=item.job_id: job_row(host, job, "succeeded"))
        ran.append(item.job_id)
        _copy(plan_results, root / stage)
    return Stores(
        root, empty, base_store, full, rerun_store, base_attempts, attempts, rerun, since, until,
        host.root / "host.sqlite", root / "plan", root / "plan-both", (ran[0], ran[1]),
    )


def _store(stores: Stores, stage: Path, tmp_path: Path) -> ImmutableArtifactBlobProvider:
    return ImmutableArtifactBlobProvider(_copy(stage, tmp_path / "store"))


def _tree(root: Path) -> dict:
    """The Store's files and their bytes, apart from what a retirement adds and what changes with every write: the
    journal, the retirement records, the trash, the retention index's generation and the manifest index's bytes,
    compared by its rows. An index with nothing in it counts as no index."""
    store = ImmutableArtifactBlobProvider(root)
    records = set()
    for name in (root / "refs" / "retired").glob("*") if (root / "refs" / "retired").exists() else ():
        records.add(name.name)
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if (
            path.is_dir() or relative == "journal" or relative.startswith(("refs/retired/", "trash/"))
            or path.name in records
        ):
            continue
        if relative == "retention/index.json":
            index = json.loads(path.read_bytes())
            index.pop("generation")
            files[relative] = index
        elif relative == "index/feedbax.sqlite":
            connection = sqlite3.connect(path)
            files[relative] = {
                table: sorted(connection.execute(f"SELECT * FROM {table}"))
                for table in ("manifests", "artifacts", "lineage_edges")
            }
            connection.close()
        elif not relative.startswith("index/"):
            files[relative] = path.read_bytes()
    empty = {
        "retention/index.json": lambda index: not (index["roots"] or index["holds"] or index["leases"]),
        "index/feedbax.sqlite": lambda tables: not any(tables.values()),
    }
    for relative, is_empty in empty.items():
        if relative in files and is_empty(files[relative]):
            del files[relative]
    assert store.root == root
    return files


def _same(left: Path, right: Path) -> None:
    """``left`` holds what ``right`` holds, and besides only objects that a collection finds no root to hold, such as
    the entries a Train stored before its last one."""
    after, before = _tree(left), _tree(right)
    unreferenced = {
        content_object_relative_path(ref.sha256).as_posix() for ref in plan_collection(
            ImmutableArtifactBlobProvider(left), stated=None, now=datetime.now(UTC) + timedelta(days=2),
        ).unreferenced
    }
    extra = sorted(after.keys() - before.keys() - unreferenced)
    missing = sorted(before.keys() - after.keys())
    changed = sorted(key for key in after.keys() & before.keys() if after[key] != before[key])
    detail = {"extra": extra, "missing": missing, "changed": changed}
    if "retention/index.json" in changed:
        ids = [{record["root_id"] for record in tree["retention/index.json"]["roots"]} for tree in (after, before)]
        detail["roots"] = {"extra": sorted(ids[0] - ids[1]), "missing": sorted(ids[1] - ids[0])}
    assert not (extra or missing or changed), detail


def _retire(store: ImmutableArtifactBlobProvider, attempts, **options):
    selection = select_attempts(store, attempts=attempts, selectors=tuple(f"--attempt {a}" for a in attempts))
    planned = plan_retirement(store, selection, **options)
    return planned


def _apply(store, attempts, **options):
    planned = _retire(store, attempts, **options)
    assert not planned.refusals, planned.refusals
    return apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))


def _check(store: ImmutableArtifactBlobProvider) -> None:
    result = check_store(store)
    assert result.findings == (), result.findings


def test_retiring_a_hosts_jobs_leaves_the_store_as_it_was(stores, module_inline_host, tmp_path):
    """The stray set's shape: the jobs one Host ran between two times, selected from its database."""
    store = _store(stores, stores.full, tmp_path)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = _save(folders, "base", _project(), store.root)
    window = [
        "--host-db", str(stores.host_db),
        "--since", datetime.fromtimestamp(stores.since, UTC).isoformat(),
        "--until", datetime.fromtimestamp(stores.until, UTC).isoformat(),
    ]
    with backend(folders.root, host=module_inline_host) as state:
        code, out, err = command(state, "store", "--json", "retire", *window, project)
        assert code == 0, err
        shown = json.loads(out)
        assert {item["attempt"] for item in shown["attempts"]} == set(stores.attempts.values())
        code, out, err = command(
            state, "store", "retire", *window, project, "--apply", shown["plan"], "--reason", "stray jobs",
        )
        assert code == 0, err
        code, out, err = command(state, "store", "retired", "--project-dir", project)
        assert code == 0, err
    _same(store.root, stores.base)
    _check(store)


def _index(store: ImmutableArtifactBlobProvider) -> CommittedResults:
    return CommittedResults(store)


def _request(store: ImmutableArtifactBlobProvider, attempt: str) -> str:
    return SuccessView(store).read_attempt(attempt).receipt.request.id


def _p_attempts(stores: Stores) -> list[str]:
    return list(stores.attempts.values())


def test_retiring_a_rerun_makes_the_result_it_superseded_current_again(stores, tmp_path):
    store = _store(stores, stores.rerun, tmp_path)
    request = _request(store, stores.attempts["evaluate"])
    previous = _index(store).attempt_ref(stores.attempts["evaluate"])
    record = _apply(store, [stores.rerun_attempt])
    assert [entry.after for entry in record.plan.attempts[0].refs if entry.name == run_ref_name(request)] == [
        run_value(previous),
    ]
    assert _index(store).authored_ref(request) == previous
    _same(store.root, stores.full)
    _check(store)


def test_a_result_retired_beside_one_it_shares_objects_with_leaves_that_one_whole(stores, tmp_path):
    store = _store(stores, stores.full, tmp_path)
    planned = _retire(store, list(stores.base_attempts))
    assert planned.plan.shared and planned.plan.objects
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    _check(store)
    train = _index(store).attempt_ref(stores.attempts["train"])
    packet = ImmutableArtifactBlobProvider(tmp_path / "packet")
    closure = StoreClosureRef(roots=(ReceiptRoot(receipt=train),), include_ancestry=True)
    sync_store(store, packet, closure, destination_ref="packets/export")
    _apply(store, _p_attempts(stores))
    _same(store.root, stores.empty)
    _check(store)


def _refusals(planned) -> dict[str, str]:
    return {refusal.subject: refusal.detail for refusal in planned.refusals}


def test_a_queued_readers_producer_is_retired_only_once_the_reader_has_succeeded(stores, tmp_path):
    """Caught: a job that waits to read a result not holding it, so that a retirement removes the result before the
    job starts; or a reader that has succeeded still holding it."""
    from feedbax.host.bindings import bindings
    from feedbax.host.store import Store

    store = _store(stores, stores.rerun, tmp_path)
    producer = SuccessView(store).read_attempt(stores.attempts["render-0"])
    host = Store(tmp_path / "host.sqlite")
    launch = {"payload": {
        "request": producer.receipt.request.model_dump(mode="json"),
        "retained": {producer.receipt.request.id: producer.ref.model_dump(mode="json")},
    }}
    with host.db:
        host.db.execute(
            "INSERT INTO jobs(id, project, request, launch, slot, data, state, store_id) VALUES (?,?,?,?,?,?,?,?)",
            ("reader", "p", "analyze:" + "4" * 64, json.dumps(launch), "light", "{}", "queued", store.read_store_id()),
        )
    queued = _refusals(_retire(store, [stores.attempts["render-0"]], bindings=bindings(host.db, store.read_store_id())))
    assert "job:reader" in queued, queued
    with host.db:
        host.db.execute("UPDATE jobs SET state='succeeded' WHERE id='reader'")
    assert not _retire(store, [stores.attempts["render-0"]], bindings=bindings(host.db, store.read_store_id())).refusals


def test_retirement_refuses_what_a_remaining_root_still_uses(stores, tmp_path):
    store = _store(stores, stores.rerun, tmp_path)
    attempts = stores.attempts
    used = _refusals(_retire(store, [attempts["train"]]))
    train = _request(store, attempts["train"])
    assert train in used[f"success:{attempts['evaluate']}"]
    superseded = _refusals(_retire(store, [attempts["evaluate"]]))
    assert superseded[f"success:{stores.rerun_attempt}"] == "supersedes a retired result"
    request = _index(store).attempt_ref(attempts["render-0"])
    render = _request(store, attempts["render-0"])
    live = _refusals(_retire(store, [attempts["render-0"]], bindings=[JobBinding(job="queued-job", request=render, state="queued")]))
    assert "job:queued-job" in live
    hold = StoreClosureRef(roots=(ReceiptRoot(receipt=request),)).model_dump(mode="json")
    assert store.compare_and_swap_ref("holds/figure", expected=None, replacement=hold)
    assert "ref:holds/figure" in _refusals(_retire(store, [attempts["render-0"]]))
    assert store.compare_and_swap_ref("holds/figure", expected=hold, replacement=None)
    broken = StoreClosureRef(roots=(ReceiptRoot(receipt=ContentObjectRef(("0" * 64, 9))),)).model_dump(mode="json")
    (store.root / "refs" / "holds").mkdir(exist_ok=True)
    (store.root / "refs" / "holds" / "broken").write_bytes(canonical_json_v2_bytes(broken))
    refused = _refusals(_retire(store, [attempts["render-0"]]))
    assert "cannot be walked" in refused.get("ref:holds/broken", ""), refused
    (store.root / "refs" / "holds" / "broken").unlink()
    record = store.store_object(b"{}")
    retiring = StoreClosureRef(roots=(record,)).model_dump(mode="json")
    assert store.compare_and_swap_ref(retirement.RETIRING_REF, expected=None, replacement=retiring)
    assert f"refs/{retirement.RETIRING_REF}" in _refusals(_retire(store, [attempts["render-0"]]))


def _inline_form(store: ImmutableArtifactBlobProvider, attempt: str) -> None:
    """Rewrite ``attempt``'s receipt in the form written before 09bbf8f1f, with its evidence inline."""
    old = _index(store).attempt_ref(attempt)
    receipt = json.loads(store.get_object(old))
    evidence = receipt.pop("evidence", None)
    receipt["provenance"] = {"evidence": evidence}
    receipt["trace"] = {"files": []}
    new = store.store_object(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode())
    for path in (*(store.root / "refs" / "runs").rglob("*"), *(store.root / "refs" / "attempts").glob("*")):
        if path.is_file() and old.sha256 in path.read_text():
            name = path.relative_to(store.root / "refs").as_posix()
            value = store.read_ref(name)
            updated = json.loads(json.dumps(value).replace(old.sha256, new.sha256).replace(
                f'"{new.sha256}", {old.size_bytes}]', f'"{new.sha256}", {new.size_bytes}]',
            ))
            assert store.compare_and_swap_ref(name, expected=value, replacement=updated)


def test_receipts_the_current_format_rejects_protect_their_objects_and_are_retired_by_attempt(stores, tmp_path):
    """b754973's shape: results in the inline form, which the current reader rejects."""
    store = _store(stores, stores.full, tmp_path)
    light = [stores.attempts[key] for key in ("analyze-0", "analyze-1", "render-0")]
    for attempt in light:
        _inline_form(store, attempt)
    assert any(finding.code == "check_incomplete" for finding in check_store(store).findings)
    render = _index(store).attempt_ref(stores.attempts["render-0"])
    planned = _retire(store, list(stores.base_attempts))
    assert not planned.refusals
    assert not set(scan_references(store, (render,))) & {ref.sha256 for ref in planned.plan.objects}
    record = _apply(store, light)
    assert all(item.scanned for item in record.plan.attempts)
    assert not set(light) & set(_index(store).attempt_refs())
    _check(store)


def test_a_root_published_after_the_plan_stops_the_commit(stores, tmp_path):
    """Apply computes the plan again under the lock: a root that now reaches a retired result refuses it, and one
    that now holds an object the plan removes changes the plan's id."""
    store = _store(stores, stores.full, tmp_path)
    render = stores.attempts["render-0"]
    planned = _retire(store, [render])
    receipt = _index(store).attempt_ref(render)
    hold = StoreClosureRef(roots=(ReceiptRoot(receipt=receipt),)).model_dump(mode="json")
    assert store.compare_and_swap_ref("holds/late", expected=None, replacement=hold)
    before = _tree(store.root)
    with pytest.raises(RetirementRefused, match="holds/late"):
        apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert _tree(store.root) == before
    assert store.compare_and_swap_ref("holds/late", expected=hold, replacement=None)

    planned = _retire(store, list(stores.base_attempts))
    receipts = {item.receipt.sha256 for item in planned.plan.attempts if item.receipt is not None}
    kept = max(
        (ref for ref in planned.plan.objects if ref.sha256 not in receipts),
        key=lambda ref: (ref.size_bytes, ref.sha256),
    )
    late = StoreClosureRef(roots=(kept,)).model_dump(mode="json")
    assert store.compare_and_swap_ref("holds/late", expected=None, replacement=late)
    before = _tree(store.root)
    with pytest.raises(PlanChanged) as changed:
        apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert _tree(store.root) == before
    now = changed.value.planned
    assert kept in now.plan.shared and kept not in now.plan.objects
    record = apply_retirement(now, now.plan.id, reason="test", source="test", keep_removed=Days(14))
    assert kept in record.shared and store.object_path(kept).exists()
    _check(store)


@pytest.mark.parametrize("step", ["roots", "files", "objects"])
def test_an_interrupted_commit_leaves_no_reference_to_a_missing_object_and_is_finished(stores, tmp_path, monkeypatch, step):
    store = _store(stores, stores.rerun, tmp_path)
    planned = _retire(store, [stores.rerun_attempt])

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        if step == "objects":
            unlinked = []
            remove = Remover.remove

            def some(self, path):
                if len(unlinked) == 3:
                    fail()
                unlinked.append(path)
                remove(self, path)

            patch.setattr(Remover, "remove", some)
        else:
            patch.setattr(retirement, f"_remove_{step}", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
    findings = check_store(store).findings
    assert [(finding.code, "interrupted" in finding.detail) for finding in findings] == [("check_incomplete", True)]
    assert "refs/retiring" in _refusals(_retire(store, [stores.attempts["render-0"]]))
    assert finish_retirement(store) is not None
    _same(store.root, stores.full)
    _check(store)


def test_a_dry_run_reads_each_receipt_once_and_writes_nothing(stores, tmp_path, monkeypatch):
    from collections import Counter

    from feedbax.persistence import artifact_custody

    store = _store(stores, stores.full, tmp_path)
    selection = select_attempts(store, attempts=stores.base_attempts, selectors=())
    directories = [path for path in [store.root, *store.root.rglob("*")] if path.is_dir()]
    reads = Counter()
    get_object = ImmutableArtifactBlobProvider.get_object

    def counted(self, ref, **kwargs):
        reads[ref.sha256 if isinstance(ref, ContentObjectRef) else ref] += 1
        return get_object(self, ref, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("a dry run took the Store lock")

    for directory in directories:
        directory.chmod(0o555)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(ImmutableArtifactBlobProvider, "get_object", counted)
            patch.setattr(artifact_custody, "_exclusive_store_lock", forbidden)
            planned = plan_retirement(store, selection)
    finally:
        for directory in directories:
            directory.chmod(0o755)
    assert not planned.refusals and planned.plan.objects
    receipts = {ref.sha256 for ref in _index(store).attempt_refs().values()}
    assert {digest: reads[digest] for digest in receipts} == dict.fromkeys(receipts, 1)


def test_a_host_database_selects_its_jobs_against_this_store_in_the_window(stores):
    from feedbax.host.store import jobs_written_to_store

    store_id = ImmutableArtifactBlobProvider(stores.full).read_store_id()
    selected = jobs_written_to_store(stores.host_db, store_id, since=stores.since, until=stores.until)
    assert {job.id for job in selected} == set(stores.attempts.values())
    assert not jobs_written_to_store(stores.host_db, "another-store", since=None, until=None)


def test_writers_cannot_name_an_object_a_retirement_removed(stores, tmp_path):
    from feedbax.contracts.artifact_custody import ContentRetentionTarget, ContentRootRecord
    from feedbax.contracts.effective_success import Product
    from feedbax.contracts.request_identity import encode_request
    from feedbax.contracts.request_refs import ContentRef
    from feedbax.persistence.effective_success import SuccessView, store_request
    from scripts.proofs.effective_binding_witness import report_request

    store = _store(stores, stores.full, tmp_path)
    record = _apply(store, list(stores.base_attempts))
    gone = record.plan.objects[0]
    assert not store.object_path(gone).exists()
    with pytest.raises((ValueError, OSError)):
        store.register_root(ContentRootRecord(
            root_id="late:root", root_kind="import",
            targets=(ContentRetentionTarget(ref_kind="object", object=gone),),
        ))
    assert "late:root" not in {root.root_id for root in retirement._read_index(store).roots}
    committed = _index(store).attempt_refs()
    request = store_request(store, encode_request(report_request("late"), {}))
    product = Product(name="late", content=ContentRef(sha256=gone.sha256, size=gone.size_bytes))
    with pytest.raises((ValueError, OSError)):
        SuccessView(store).publish(request, attempt="late", products={"report": (product,)})
    assert _index(store).attempt_refs() == committed
    named = StoreClosureRef(roots=(gone,)).model_dump(mode="json")
    for name in ("jobs/late", "checkpoints/late/tx-late", "held/train:late", "packets/late"):
        with pytest.raises(ValueError, match="absent object"):
            store.compare_and_swap_ref(name, expected=None, replacement=named)
        assert store.read_ref(name) is None


def _state(root: Path) -> dict:
    """What a retirement can remove or change, by the path its listing gives."""
    files = {
        path.relative_to(root).as_posix(): path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() != "journal"
        and not path.relative_to(root).as_posix().startswith(("index/", "retention/"))
    }
    index = root / "retention" / "index.json"
    parts = {
        f"retention/index.json#{root_id['root_id']}": True
        for root_id in (json.loads(index.read_bytes())["roots"] if index.exists() else ())
    }
    connection = sqlite3.connect(root / "index" / "feedbax.sqlite")
    parts.update({f"index/feedbax.sqlite#manifests/{row}": True for (row,) in connection.execute("SELECT id FROM manifests")})
    connection.close()
    return {"files": files, "parts": parts}


def test_the_json_listing_names_exactly_what_an_apply_removes(stores, inline_host, tmp_path):
    store = _store(stores, stores.rerun, tmp_path)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = _save(folders, "p", _project(), store.root)
    selectors = [
        argument for attempt in (*stores.base_attempts, stores.rerun_attempt, stores.attempts["render-0"])
        for argument in ("--attempt", attempt)
    ]
    before = _state(store.root)
    with backend(folders.root, host=inline_host) as state:
        code, out, err = command(state, "store", "retire", *selectors, project, "--json")
        assert code == 0, (err, json.loads(out)["refusals"] if out else None)
        listing = json.loads(out)
        code, _, err = command(state, "store", "retire", *selectors, project, "--apply", listing["plan"], "--reason", "t")
        assert code == 0, err
        code, out, err = command(state, "store", "retired", "--project-dir", project, "--json")
        assert code == 0, err
        recorded = json.loads(out)
    after = _state(store.root)

    entries = [*listing["removes"], *(entry for item in listing["attempts"] for entry in item["removes"])]
    assert listing["keeps"] and any(entry.get("restores") for entry in entries)
    assert {kind for kind in listing["totals"]} >= {"object", "file", "ref", "manifest row"}
    removed_files = {path: size for path, size in before["files"].items() if path not in after["files"]}
    changed_files = {
        path for path in before["files"].keys() & after["files"].keys()
        if (store.root / path).read_bytes() != (stores.rerun / path).read_bytes()
    }
    restored = {entry["path"] for entry in entries if entry.get("restores") and entry["size"] is not None}
    assert removed_files == {
        entry["path"]: entry["size"] for entry in entries if entry["size"] is not None and entry["path"] not in restored
    }
    assert changed_files == restored
    assert set(after["files"]) - set(before["files"]) <= {
        path for path in after["files"] if path.startswith(("refs/retired/", "artifacts/", "trash/"))
    }
    removed_parts = {path for path, value in before["parts"].items() if after["parts"].get(path) != value}
    assert removed_parts == {entry["path"] for entry in entries if entry["size"] is None}
    for entry in listing["keeps"]:
        assert entry["path"] in after["files"]
    assert {key: recorded[key] for key in ("plan", "attempts", "removes", "keeps")} == {
        key: listing[key] for key in ("plan", "attempts", "removes", "keeps")
    }


def _plan_root(store: ImmutableArtifactBlobProvider):
    (record,) = (record for record in retirement._read_index(store).roots if record.root_id.startswith("studio-train-plan:"))
    (target,) = record.targets
    return record.root_id, target.object, set(json.loads(store.get_object(target.object))["requests"].values())


def test_a_plan_admitted_with_more_rows_than_ran_is_removed_with_the_rows_that_ran(stores, tmp_path):
    store = _store(stores, stores.plan, tmp_path)
    key, plan, listed = _plan_root(store)
    assert len(listed) == 2
    record = _apply(store, [stores.plan_attempts[0]])
    assert key in record.plan.import_roots
    assert not store.object_path(plan).exists()
    assert not any(root.root_id == key for root in retirement._read_index(store).roots)
    _check(store)


def test_a_plan_stays_while_an_unrun_request_has_a_job_or_a_result(stores, tmp_path):
    store = _store(stores, stores.plan, tmp_path)
    key, plan, listed = _plan_root(store)
    ran = _index(store).attempt_ref(stores.plan_attempts[0])
    (unrun,) = listed - {json.loads(store.get_object(ran))["request"]["id"]}
    queued = _retire(store, [stores.plan_attempts[0]], bindings=[JobBinding(job="queued-job", request=unrun, state="queued")])
    assert not queued.refusals and key not in queued.plan.import_roots and plan not in queued.plan.objects
    both = ImmutableArtifactBlobProvider(_copy(stores.plan_both, tmp_path / "both"))
    remaining = _retire(both, [stores.plan_attempts[0]])
    assert not remaining.refusals and key not in remaining.plan.import_roots and plan not in remaining.plan.objects
