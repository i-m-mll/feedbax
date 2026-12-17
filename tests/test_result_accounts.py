"""Read many saved results without reading them again, and without keeping a stale answer."""

from collections import Counter
from hashlib import sha256
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from feedbax.persistence.liveness import Days
from feedbax import _secure_fs, result_accounts
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import AttemptProvenance, CodeTrace, ReceiptEvidence, SourcePath, SourceSnapshot
from feedbax.contracts.effective_success import Product
from feedbax.contracts.jobs import JobReceipt, JobStatus
from feedbax.contracts.report_document import ReportDocument, ReportText
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.request_specs import ReportRequestSpec
from feedbax.host.records import JobsSnapshot
from feedbax.jobs import PlanJobReader
from feedbax.keeping import Writer, underway
from feedbax.kept_store_reads import KeptStoreReads
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import publish_dataset
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.evidence import stage_evidence, store_execution_evidence
from feedbax.persistence.retirement import apply_retirement, plan_retirement, select_attempts
from feedbax.persistence.store_check import recorded_damage
from feedbax.persistence.store_damage import clear_damage, record_damage
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.device_number import _stat_path
from tests.support.host import ended, job_row, token
from tests.support.hang import HANG_SECONDS
from tests.support.silent_files import silent_backend_files
from tests.support.object_memo import forget_read_objects, in_host_process
from tests.support.published_dataset import gain_dataset, not_kept_dataset
from tests.support.saved_project import save_project
from web.e2e.studio.fixtures.report_task_names import report_task_names_project
from tests.support.application_registry import application_registries, new_application_registry_bundle

pytestmark = pytest.mark.count


@contextmanager
def opened_objects(store: ImmutableArtifactBlobProvider):
    """Count the Store's opens of its objects outside the threads that stand for the Host's process."""
    opens: Counter[str] = Counter()
    original = _secure_fs.open_existing_path

    def counted(path, **options):
        if not in_host_process():
            opens[Path(path).name] += 1
        return original(path, **options)

    _secure_fs.open_existing_path = counted
    try:
        yield opens
    finally:
        _secure_fs.open_existing_path = original
        names = {path.name for path in (store.root / "artifacts" / "sha256").rglob("*") if path.is_file()}
        for name in opens.keys() - names:
            del opens[name]


class _SavedReports:
    """A project whose reports share one earlier execution, and whose first report ran twice."""

    def __init__(self, root: Path) -> None:
        self.project = root / "project"
        self.project.mkdir()
        self.source = self.project / "used.py"
        self.source.write_text("def used(): return 1\n")
        self.lock = self.project / "uv.lock"
        self.lock.write_text('[[package]]\nname = "numpy"\nversion = "1.0"\n')
        self.store = ImmutableArtifactBlobProvider(root / "store")
        snapshot = SourceSnapshot(
            path=SourcePath(scope="project", path="used.py"),
            content=self.store.store_object(self.source.read_bytes()), entered=("used",),
        )
        self.trace = CodeTrace(
            sources=(snapshot,), registry=(), files=(), environment={"numpy": "1.0"}, indeterminate=(),
        )
        self.prefix = store_execution_evidence(self.store, self.evidence("prefix", ()))
        self.published = {}
        self.first = self.publish("first", "First")
        self.second = self.publish("second", "First")
        self.other = self.publish("other", "Other")
        self.jobs = [self.job(result) for result in (self.first, self.second)]
        self.requests = {self.first.receipt.request.id, self.other.receipt.request.id}

    def evidence(
        self, attempt: str, prefixes: tuple[ContentObjectRef, ...], trace: CodeTrace | None = None,
    ) -> ReceiptEvidence:
        started = datetime(2026, 1, 1, tzinfo=UTC)
        return ReceiptEvidence(
            attempt=attempt, trace=(trace or self.trace).model_copy(update={"prefixes": prefixes}),
            provenance=AttemptProvenance(
                feedbax_commit="witness", feedbax_dirty=False, lock_sha256=None, platform="cpu",
                started_at=started, ended_at=started + timedelta(hours=1),
            ),
        )

    def publish(self, attempt: str, title: str, trace: CodeTrace | None = None):
        report = ReportDocument(title=title, blocks=(ReportText(markdown=title),))
        request = store_request(self.store, encode_request(ReportRequestSpec(document=report), {}))
        blob = self.store.store_object(attempt.encode())
        staged = stage_evidence(self.store, self.evidence(attempt, (self.prefix,), trace))
        return SuccessView(self.store).publish_bound(
            request, attempt=attempt, bindings={}, execution_evidence=staged,
            products={"report": (Product(
                name="report", content=ContentRef(sha256=blob.sha256, size=blob.size_bytes),
            ),)},
        )

    def job(self, result) -> dict:
        receipt = JobReceipt(manifest_id=result.receipt.attempt, manifest_sha256=result.ref.sha256)
        return {
            "id": result.receipt.attempt, "request": result.receipt.request.id, "state": "succeeded",
            "project": "reports", "continues": None, "continued": False, "unpublished": False,
            "edges": [], "progress": None, "phase": None,
            "data": {"manifest_root": str(self.store.root)},
            "outcome": {
                "receipt": receipt.model_dump(mode="json"), "store_success": result.ref.model_dump(mode="json"),
            },
        }

    def backend(self, kept: Path | None = None, *, code: str = "code") -> PlanJobReader:
        """A new backend's reader, which holds nothing; it keeps what it reads of the Store in the folder ``kept``."""
        result_accounts._store_accounts.cache_clear()
        kept_reads = None if kept is None else KeptStoreReads(kept, lambda _project: code, Writer("kept"))
        self.writer = None if kept_reads is None else kept_reads.writer
        inline_host = SimpleNamespace(
            jobs_snapshot=lambda **_: JobsSnapshot(cursor={"instance": "one", "position": 1}, jobs=self.jobs),
            touched_requests=lambda **_: {"cursor": {"instance": "one", "position": 1}, "requests": []},
        )
        self.reader = PlanJobReader(inline_host, registries=new_application_registry_bundle(), kept_reads=kept_reads)
        return self.reader

    def read(self):
        reader = self.reader
        reads = reader.open_store(self.store.root, self.project)
        attempts = reader.read_plan_attempts(
            project="reports", store=self.store.root, requests=self.requests,
            project_root=self.project, reads=reads,
        ).by_request
        reads.view.finish_project_read()
        return attempts

    def shown(self):
        """Each request's attempts as a response that shows them reads them, with their results' notices."""
        return {
            request: (attempts, [attempt.notice.read() if attempt.notice else None for attempt in attempts])
            for request, attempts in self.read().items()
        }


@pytest.fixture
def reports(tmp_path, monkeypatch):
    with silent_backend_files(monkeypatch):
        reports = _SavedReports(tmp_path)
        reports.backend()
        yield reports


@contextmanager
def _told(reports: _SavedReports) -> Iterator[None]:
    """Return from the block once the file source has told the backend's kept values of a change made in it."""
    dropped = Event()
    with reports.reader.kept_validity.subscribed(lambda _: dropped.set()):
        yield
        assert dropped.wait(HANG_SECONDS), "the file source did not tell the change"


def test_results_that_share_a_prefix_read_it_once_and_a_second_read_opens_no_object(reports, monkeypatch):
    """Reading results again must not cost more as a project saves more of them."""
    views = []
    built = SuccessView.__init__
    monkeypatch.setattr(SuccessView, "__init__", lambda self, store: (views.append(self), built(self, store))[1])

    forget_read_objects(monkeypatch)
    with opened_objects(reports.store) as first:
        before = reports.read()
    assert first[reports.store.object_path(reports.prefix).name] == 1
    assert len(views) == 1
    assert [row.job_id for row in before[reports.first.receipt.request.id]] == ["first", "second"]

    with opened_objects(reports.store) as second:
        assert reports.read() == before
    assert not second


def _edit_source(reports):
    """Edit the source, and read it as the file source does on its event."""
    with _told(reports):
        reports.source.write_text("def used(): return 2\n")
        reports.reader.kept_validity.files.read([str(reports.source)])


def _change_lock(reports):
    reports.lock.write_text('[[package]]\nname = "numpy"\nversion = "2.0"\n')


def _publish_again(reports):
    reports.publish("newest", "Other")


def _record_damage(reports):
    product, = reports.other.receipt.products["report"]
    ref = ContentObjectRef((product.content.sha256, product.content.size))
    with reports.store._exclusive_lock():
        record_damage(reports.store, ref, ValueError("The bytes changed."), verifier="test")


def _retire(reports):
    planned = plan_retirement(reports.store, select_attempts(reports.store, attempts=["other"], selectors=("test",)))
    apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))


@pytest.mark.parametrize(("earlier", "change", "expected"), [
    (None, _edit_source, ("other", JobStatus.SUCCEEDED, "current")),
    (None, _change_lock, ("other", JobStatus.SUCCEEDED, "current")),
    (None, _publish_again, ("newest", JobStatus.SUCCEEDED, "current")),
    (None, _record_damage, ("other", JobStatus.CORRUPT, None)),
    (None, _retire, None),
])
def test_a_process_that_has_read_before_replies_like_a_new_one_after_a_change(reports, earlier, change, expected):
    """A change to anything the answer depends on must show in the next read; a retired result is no longer one."""
    request = reports.other.receipt.request.id
    (other,) = reports.read()[request]
    assert other.validity.state == "current"
    if earlier is not None:
        earlier(reports)
    before = reports.shown()

    change(reports)
    warm = reports.shown()
    reports.backend()
    assert warm == reports.shown()
    assert warm != before
    if expected is None:
        assert warm[request] == ((), [])
        return
    (row,), _ = warm[request]
    assert (row.job_id, row.status, row.validity and row.validity.state) == expected


def _activity(reports: _SavedReports, job: dict):
    """The job's row in Activity, as a backend reads it."""
    from feedbax.jobs import JobService

    row = job | {
        "submitted_at_ms": 1, "ended_at_ms": 2, "continued": False, "outcome": job["outcome"] | {"outcome": "succeeded"},
    } | {"data": job["data"] | {
        "run_key": "default/report/default", "stage_id": "report", "scenario_id": "default", "label": "Report",
        "coordinates": {},
    }}
    host = SimpleNamespace(
        jobs_snapshot=lambda **_: JobsSnapshot(cursor={"instance": "one", "position": 1}, jobs=[row]),
        record_get_many=lambda keys: {}, address_requests=lambda keys: {},
    )
    (activity,) = JobService(host, new_application_registry_bundle()).activity_snapshot().rows
    return activity


def test_a_retired_result_reads_as_removed_until_it_is_restored_and_a_lost_one_as_damaged(reports):
    """Caught: a succeeded job whose result a retirement removed reads as damaged, or reading it records damage in the
    Store, or its Activity row does not say when it was removed; a read of a removed object records it missing; a
    restored result is not that job's result again; or a result lost with no
    retirement record reads as removed and hides the loss."""
    from feedbax.persistence.collection import restore

    job = reports.job(reports.other)
    reports.jobs.append(job)
    reports.backend()
    request = job["request"]

    def status() -> JobStatus:
        (row,) = reports.read()[request]
        return row.status

    def retire(keep: int):
        planned = plan_retirement(reports.store, select_attempts(reports.store, attempts=["other"], selectors=("t",)))
        return apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(keep))

    def damage() -> set[Path]:
        return set((reports.store.root / "integrity").rglob("*"))

    assert status() is JobStatus.SUCCEEDED
    record = retire(14)
    assert status() is JobStatus.REMOVED
    activity = _activity(reports, job)
    assert (activity.status, activity.reason) == (JobStatus.REMOVED, None)
    assert activity.result_removed_at_ms == int(record.retired_at.timestamp() * 1000)
    restore(reports.store, record.id)
    assert status() is JobStatus.SUCCEEDED and _activity(reports, job).status is JobStatus.SUCCEEDED

    before = damage()
    record = retire(0)
    reports.backend()
    assert status() is JobStatus.REMOVED and _activity(reports, job).status is JobStatus.REMOVED
    assert damage() == before
    with pytest.raises(FileNotFoundError):
        reports.store.get_object(reports.other.ref)
    assert damage() == before
    assert recorded_damage(reports.store) == () and not SuccessView(reports.store).damaged()

    name = f"retired/{record.id}"
    reports.store.compare_and_swap_ref(name, expected=reports.store.read_ref(name), replacement=None)
    reports.backend()
    assert status() is JobStatus.CORRUPT


def _results(root: Path, *, asked: int, others: int, history: int, files: tuple = ()) -> _SavedReports:
    """Saved reports: ``asked`` requests the check asks for, each run ``history`` times before its current result, and
    ``others`` it does not ask for. The code of every second asked request also read `other.py`, and every result
    recorded the data ``files``."""
    root.mkdir(parents=True, exist_ok=True)
    reports = _SavedReports(root)
    reports.trace = reports.trace.model_copy(update={"files": files})
    other = reports.project / "other.py"
    other.write_text("def other(): return 1\n")
    traced = reports.trace.model_copy(update={"sources": (*reports.trace.sources, SourceSnapshot(
        path=SourcePath(scope="project", path="other.py"), content=reports.store.store_object(other.read_bytes()),
        entered=("other",),
    ))})
    reports.jobs, reports.requests = [], set()
    for index in range(asked):
        for attempt in range(history + 1):
            result = reports.publish(f"asked-{index}-{attempt}", f"Asked {index}", traced if index % 2 else None)
            reports.jobs.append(reports.job(result))
        reports.requests.add(result.receipt.request.id)
    for index in range(others):
        reports.jobs.append(reports.job(reports.publish(f"other-{index}", f"Other {index}")))
    reports.backend()
    return reports


@contextmanager
def _assessed(monkeypatch) -> Iterator[Counter[str]]:
    """Count the results whose validity is decided, whose inputs are compared, whose objects are looked up for damage
    and whose receipts are parsed while the block runs."""
    from feedbax.validity import project_admission

    counts: Counter[str] = Counter()
    with monkeypatch.context() as patch:
        for module, name in (
            (project_admission, "observe_files"), (project_admission, "observe_notice"),
            (project_admission, "current_input_differences"),
            (result_accounts, "require_sound"), (result_accounts, "read_success_object"),
        ):
            def counted(*args, _name=name, _original=getattr(module, name), **kwargs):
                counts[_name] += 1
                return _original(*args, **kwargs)
            patch.setattr(module, name, counted)
        yield counts


@contextmanager
def _store_files(store: ImmutableArtifactBlobProvider, monkeypatch) -> Iterator[Counter[str]]:
    """Count each stat, lstat, open and listing of a path in the Store other than its journal while the block runs,
    by the path's place in the Store. A reader's check that the Store's folder is no link is not counted."""
    import builtins
    import io
    import os

    root = str(store.root)
    touched: Counter[str] = Counter()

    def note(path, dir_fd=None) -> None:
        found = _stat_path(path, dir_fd)
        if found.startswith(root + os.sep) and found != os.path.join(root, "journal"):
            touched[os.path.relpath(found, root)] += 1

    with monkeypatch.context() as patch:
        for module, call in (
            (os, "stat"), (os, "lstat"), (os, "open"), (os, "listdir"), (os, "scandir"), (io, "open"),
            (builtins, "open"),
        ):
            def counted(path=".", *args, _original=getattr(module, call), dir_fd=None, **kwargs):
                note(path, dir_fd)
                if dir_fd is not None:
                    kwargs["dir_fd"] = dir_fd
                return _original(path, *args, **kwargs)
            patch.setattr(module, call, counted)
        yield touched


def test_a_check_of_unchanged_results_decides_reads_and_looks_up_nothing(tmp_path, monkeypatch):
    """Caught: every check decides each result's validity again, reads its receipt, looks up each object it owns for
    damage, or reads the Store's refs, damage records or objects to learn that nothing changed, so a warm check costs
    time per row, per earlier attempt and per object of a receipt; or a publish of one request makes the next check
    compute again what results of other requests read.

    Varies what is asked, the project's other results, the earlier attempts of the asked requests, and the checks
    made before."""
    variants = {
        "few asked": dict(asked=2, others=0, history=0),
        "more asked": dict(asked=6, others=0, history=0),
        "other results": dict(asked=2, others=6, history=0),
        "earlier attempts": dict(asked=2, others=0, history=3),
        "earlier checks": dict(asked=2, others=0, history=0, checks=4),
    }
    published: dict[str, Counter[str]] = {}
    for name, sizes in variants.items():
        checks = sizes.pop("checks", 1)
        reports = _results(tmp_path / name, **sizes)
        with _assessed(monkeypatch) as cold:
            for _ in range(checks):
                first = reports.read()
        assert cold["observe_files"] >= sizes["asked"], (name, cold)
        with _assessed(monkeypatch) as warm, _store_files(reports.store, monkeypatch) as touched:
            assert reports.read() == first
        assert (warm, touched) == (Counter(), Counter()), (name, warm, +touched)
        reports.jobs.append(reports.job(reports.publish("asked-0-again", "Asked 0")))
        with _assessed(monkeypatch) as published[name]:
            reports.read()
        assert published[name]["observe_files"] == 1, (name, published[name])
    assert len({frozenset(counts.items()) for counts in published.values()}) == 1, published


def _restarted(reports: _SavedReports, kept: Path, monkeypatch, **options) -> tuple[dict, Counter[str]]:
    """What a new backend that keeps its reads in ``kept`` shows, and the Store objects it opens for it; it has
    written what it keeps when this returns."""
    reports.backend(kept, **options)
    forget_read_objects(monkeypatch)
    with opened_objects(reports.store) as opens:
        shown = reports.shown()
    reports.writer.flush()
    return shown, opens


def test_a_new_backend_reads_only_the_results_published_since_the_last_one(tmp_path, monkeypatch):
    """Caught: a backend that starts over an unchanged Store reads saved results again; or a new result, whose
    publication writes again the objects it shares with the others, makes the next start read those others.

    Varies what is asked, the project's other results, the earlier attempts of the asked requests, and the backends
    that ran before."""
    variants = {
        "few asked": dict(asked=2, others=0, history=0),
        "more asked": dict(asked=6, others=0, history=0),
        "other results": dict(asked=2, others=6, history=0),
        "earlier attempts": dict(asked=2, others=0, history=3),
        "earlier backends": dict(asked=2, others=0, history=0, backends=3),
    }
    added = {}
    for name, sizes in variants.items():
        backends, kept = sizes.pop("backends", 1), tmp_path / name / "kept"
        reports = _results(tmp_path / name, **sizes)
        for _ in range(backends):
            first, _ = _restarted(reports, kept, monkeypatch)
        assert _restarted(reports, kept, monkeypatch) == (first, Counter()), name

        held = {path.name for path in (reports.store.root / "artifacts").rglob("*") if path.is_file()}
        reports.jobs.append(reports.job(result := reports.publish("again", "Asked 0")))
        _, opens = _restarted(reports, kept, monkeypatch)
        own = {path.name for path in (reports.store.root / "artifacts").rglob("*") if path.is_file()} - held
        shared = {reports.store.object_path(ref).name for ref in SuccessView(reports.store).owned_objects(
            result.ref, result.receipt,
        )}
        assert result.ref.sha256 in opens and opens.keys() <= own | shared, (name, opens)
        added[name] = opens.total()
        assert not _restarted(reports, kept, monkeypatch)[1], name
    assert len(set(added.values())) == 1, added


def _rewrite(path: Path, data: bytes) -> None:
    path.chmod(0o600)
    path.write_bytes(data)
    path.chmod(0o400)


def _damage_receipt(reports):
    path = reports.store.object_path(reports.other.ref)
    _rewrite(path, b"x" * path.stat().st_size)


def _lose_evidence(reports):
    reports.store.object_path(reports.other.receipt.evidence).unlink()


def _settle_damage(reports):
    with reports.store._exclusive_lock():
        clear_damage(reports.store, reports.other.receipt.products["report"][0].content.sha256)


def _release_as_retired(reports):
    _retire(reports)
    reports.jobs.append(reports.job(reports.other))


def _restore(reports):
    from feedbax.persistence.collection import restore

    (name,) = (path.name for path in (reports.store.root / "refs" / "retired").iterdir())
    restore(reports.store, name)


@pytest.mark.parametrize(("earlier", "change"), [
    (None, lambda reports: reports.source.write_text("def used(): return 2\n")),
    (None, _change_lock),
    (None, _publish_again),
    (None, _record_damage),
    (_record_damage, _settle_damage),
    (None, _release_as_retired),
    (_release_as_retired, _restore),
    (None, _damage_receipt),
    (None, _lose_evidence),
], ids=["source", "lock", "publish", "damage", "settled", "retired", "restored", "bytes", "lost"])
def test_a_change_made_while_no_backend_ran_shows_at_the_next_start(reports, earlier, change, tmp_path, monkeypatch):
    """Caught: a new backend shows what an earlier one read of a result that was since published again, retired,
    restored, damaged or lost, or whose source or environment changed."""
    if earlier is not None:
        earlier(reports)
    before, _ = _restarted(reports, tmp_path / "kept", monkeypatch)
    change(reports)
    after, _ = _restarted(reports, tmp_path / "kept", monkeypatch)
    again, _ = _restarted(reports, tmp_path / "kept", monkeypatch)
    anew, _ = _restarted(reports, tmp_path / "anew", monkeypatch)
    assert after == again == anew
    assert after != before


def test_a_result_stated_again_while_no_backend_ran_is_read_from_its_new_receipt(tmp_path, monkeypatch):
    """Caught: a new backend goes on reading the receipt that Keep Result or a release superseded, so an output reads
    as kept when it is not, or the reverse."""
    with silent_backend_files(monkeypatch):
        reports = _SavedReports(tmp_path)
        held = not_kept_dataset(reports.store, "gain", "gain")
        kept, request = tmp_path / "kept", held.receipt.request.id

        def standing():
            reports.backend(kept)
            view = reports.reader.open_store(reports.store.root, reports.project).view
            found = view.standing(request, view.authored_ref(request))
            reports.writer.flush()
            return found.ref, found.success.products

        assert standing() == standing() == (held.ref, held.receipt.products)
        publish_dataset(reports.store, gain_dataset(3.0))
        restated = SuccessView(reports.store).keep(held.ref, {"output"})
        assert standing() == standing() == (restated.ref, restated.receipt.products)
        assert restated.ref != held.ref


def test_what_is_kept_waits_for_the_answer_and_losing_it_changes_only_time(reports, tmp_path, monkeypatch):
    """Caught: an answer waits for the cache, or is slowed by it, as keeping starts while it is made; other code uses what
    this code kept; a damaged file fails the read or stays; or a file removed under a running backend ends its keeping."""
    import shutil

    folder = tmp_path / "kept"
    reports.backend(folder)
    with underway():
        first = reports.shown()
        assert reports.writer is not None and not list(folder.rglob("*.sqlite"))
    reports.writer.flush()
    (file,) = folder.rglob("*.sqlite")
    assert not _restarted(reports, folder, monkeypatch)[1]

    shown, opens = _restarted(reports, folder, monkeypatch, code="other")
    assert shown == first and opens
    assert not file.exists(), "what other code kept is dropped"

    (file,) = folder.rglob("*.sqlite")
    for other in file.parent.iterdir():
        other.write_bytes(b"damaged" * 1000)
    shown, opens = _restarted(reports, folder, monkeypatch, code="other")
    assert shown == first and opens
    assert _restarted(reports, folder, monkeypatch, code="other")[0] == first
    assert not _restarted(reports, folder, monkeypatch, code="other")[1]

    shutil.rmtree(folder)
    reports.jobs.append(reports.job(reports.publish("newest", "Other")))
    reports.shown()
    reports.writer.flush()
    assert _restarted(reports, folder, monkeypatch, code="other")[0] == _restarted(
        reports, tmp_path / "anew", monkeypatch,
    )[0]


def test_what_no_backend_uses_is_removed(tmp_path, monkeypatch):
    """Caught: what was kept of a result that no read asks for again stays for good; or what is still used goes."""
    import sqlite3

    from feedbax import kept_store_reads

    reports = _results(tmp_path, asked=2, others=0, history=0)
    folder, today = tmp_path / "kept", kept_store_reads._today()

    def rows() -> int:
        (file,) = folder.rglob("*.sqlite")
        with sqlite3.connect(file) as db:
            return db.execute("SELECT count(*) FROM reads").fetchone()[0]

    _restarted(reports, folder, monkeypatch)
    both = rows()
    reports.requests.pop()
    reports.jobs = [job for job in reports.jobs if job["request"] in reports.requests]
    for days in (kept_store_reads._UNUSED_DAYS - 1, kept_store_reads._UNUSED_DAYS + 1):
        monkeypatch.setattr(kept_store_reads, "_today", lambda days=days: today + days)
        assert not _restarted(reports, folder, monkeypatch)[1]
        assert _restarted(reports, folder, monkeypatch)[1] == Counter()
    assert 0 < rows() < both


def test_a_check_of_intact_results_looks_up_no_retirement_whatever_was_retired_or_the_rest(tmp_path, monkeypatch):
    """Caught: a check looks up a retirement for each succeeded job rather than only for one whose attempt has no ref,
    so a status of intact rows pays for the Store's retirements.

    Varies the attempts the Store's retirements removed and the project's other results."""
    from feedbax.persistence.receipt_summaries import ReceiptSummaries

    lookups: Counter[str] = Counter()
    for cls, name in ((ReceiptSummaries, "removal"), (result_accounts.ResultView, "removal")):
        def counted(self, *args, _name=f"{cls.__name__}.{name}", _original=getattr(cls, name)):
            lookups[_name] += 1
            return _original(self, *args)
        monkeypatch.setattr(cls, name, counted)
    for others in (0, 6):
        for retired in (0, 50):
            reports = _results(tmp_path / f"{others}-{retired}", asked=2, others=others, history=0)
            if retired:
                gone = [reports.publish(f"gone-{index}", f"Gone {index}").receipt.attempt for index in range(retired)]
                planned = plan_retirement(reports.store, select_attempts(reports.store, attempts=gone, selectors=("t",)))
                apply_retirement(planned, planned.plan.id, reason="test", source="test", keep_removed=Days(14))
            reports.backend()
            assert all(row.status is JobStatus.SUCCEEDED for rows in reports.read().values() for row in rows)
            assert not lookups, (others, retired, lookups)


def test_a_restarted_backend_walks_no_evidence_for_files_and_hashes_no_unchanged_data_file(tmp_path, monkeypatch):
    """Caught: a backend that starts again walks every result's evidence, and the evidence it continues, to learn the
    data files it recorded, or hashes each of those files again though none changed, so a first check after a restart
    costs what a first-ever check does. A row's standing still reads its own evidence once, for the provenance it
    shows.

    Varies what is asked; the record and the digests are kept in the cache folder, as a backend's are."""
    import os
    import time

    from feedbax.contracts.code_validity import FileSnapshot
    from feedbax.home import CACHE_VARIABLE
    from feedbax.persistence import receipt_summaries
    from feedbax.validity import occurrence, source

    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "cache"))
    for asked in (2, 6):
        content = b"a,b\n1,2\n"
        recorded = FileSnapshot(path=SourcePath(scope="project", path="data.csv"), sha256=sha256(content).hexdigest())
        reports = _results(tmp_path / str(asked), asked=asked, others=0, history=0, files=(recorded,))
        data = reports.project / "data.csv"
        data.write_bytes(content)
        earlier = time.time() - 10
        os.utime(data, (earlier, earlier))
        first = reports.read()
        assert all(attempt.validity.state == "current" for attempts in first.values() for attempt in attempts)
        view = SuccessView(reports.store)
        own = {
            reports.store.object_path(view.read_receipt(ContentObjectRef.model_validate(
                job["outcome"]["store_success"],
            )).evidence).name
            for job in reports.jobs
        }
        earlier_evidence = reports.store.object_path(reports.prefix).name
        receipt_summaries._studio.cache_clear()
        source._admission_catalog.cache_clear()
        monkeypatch.setattr(occurrence, "_digests", {})
        monkeypatch.setattr(source, "_files", {})
        reports.backend()
        forget_read_objects(monkeypatch)
        hashed = []
        digest = occurrence.file_digest
        monkeypatch.setattr(
            occurrence, "file_digest",
            lambda stream, name, hashed=hashed, digest=digest: (hashed.append(stream.name), digest(stream, name))[1],
        )
        with opened_objects(reports.store) as opens:
            assert reports.read() == first
        assert earlier_evidence not in opens and all(opens[name] == 1 for name in own), (asked, opens)
        assert str(data) not in hashed, (asked, hashed)


def test_a_change_observes_again_only_the_results_that_read_it(tmp_path, monkeypatch):
    """Caught: a changed source file, or a new result of one request, makes the next check decide every result
    again; a changed source file makes a check decide any result again, though only its notice can change; or a
    shown result that read the changed file keeps its earlier notice."""
    with silent_backend_files(monkeypatch):
        reports = _results(tmp_path, asked=6, others=0, history=0)
        reports.shown()
        other = reports.project / "other.py"
        with _told(reports):
            other.write_text("def other(): return 2\n")
            reports.reader.kept_validity.files.read([str(other)])
        with _assessed(monkeypatch) as edited:
            changed = reports.shown()
        assert (edited["observe_files"], edited["observe_notice"]) == (0, 3), edited
        noticed = {
            attempt.job_id for attempts, notices in changed.values() for attempt, notice in zip(attempts, notices)
            if notice is not None
        }
        assert noticed == {f"asked-{index}-0" for index in (1, 3, 5)}
        reports.publish("asked-0-again", "Asked 0")
        with _assessed(monkeypatch) as published:
            reports.read()
        assert (published["observe_files"], published["observe_notice"]) == (1, 0), published


def test_a_figure_read_and_a_run_read_only_the_results_they_need(inline_host, tmp_path, monkeypatch):
    """One product must not cost a whole Plan read, and a Run must not read a result once per request."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    save_project(ProjectFolderService(tmp_path, application_registries()).root / "reports", report_task_names_project())
    store = ImmutableArtifactBlobProvider(tmp_path / "reports" / "results")
    path = "/api/projects/reports"

    def expect(response, status=200):
        assert response.status_code == status, response.text
        return response

    def receipt(job_id):
        view = SuccessView(store)
        ref = view.attempt_ref(job_id)
        assert ref is not None
        return ref, view.read_receipt(ref)

    def name(ref):
        return store.object_path(ref).name

    def committed():
        """The receipts of this Store's jobs, on a Host that other tests also use."""
        return [
            ContentObjectRef.model_validate(job["outcome"]["store_success"])
            for job in inline_host.jobs() if job["data"].get("manifest_root") == str(store.root)
        ]

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        service = client.app.state.project_plan
        revision = expect(client.post(path + "/op/readProject", json={})).json()["revision"]

        def run(label, steps):
            items = expect(client.post(f"{path}/train-runs", json={
                "revision": revision, "token": token(label),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            }), 202).json()["items"]
            for item in items:
                if item["disposition"] == "admitted":
                    job = ended(inline_host, item["job_id"])
                    assert job["state"] == "succeeded", job["outcome"]
            return items

        run("build", ["rollout", "plot", "report"])
        results = {
            key: history.result for key, history in service.read("reports", revision=revision).light.items()
        }
        figure = next(result for result in results.values() if "figure" in result.products)
        report = next(result for result in results.values() if "report" in result.products)
        receipts = {name(receipt(result.job_id)[0]) for result in results.values()}
        committed_receipts = committed()
        assert receipts <= {name(ref) for ref in committed_receipts}
        receipts |= {name(ref) for ref in committed_receipts}

        for url, shown in (
            (figure.products["figure"], figure), (report.products["report"], report),
            (report.products["report"].replace("report.html", "plotly.min.js"), report),
        ):
            result_accounts._store_accounts.cache_clear()
            forget_read_objects(monkeypatch)
            with opened_objects(store) as opens:
                expect(client.get(url))
            assert opens.keys() & receipts == {name(receipt(shown.job_id)[0])}

        settled = service.folders.read_plan("reports", revision=revision)
        keys = tuple(row.key for row in settled.plan.rows)
        evidence = {name(SuccessView(store).read_receipt(ref).evidence) for ref in committed_receipts}
        jobs = service.jobs
        result_accounts._store_accounts.cache_clear()
        forget_read_objects(monkeypatch)
        with opened_objects(store) as opens:
            reused = jobs.admit_plan(
                service.folders, settled, run_keys=keys, token=token("reuse"),
            )
        assert {item.disposition for item in reused.items} == {"reused"}
        assert {opened: opens[opened] for opened in receipts | evidence} == dict.fromkeys(receipts | evidence, 1)

        product, = receipt(figure.job_id)[1].products["figure"]
        damaged = ContentObjectRef((product.content.sha256, product.content.size))
        with store._exclusive_lock():
            record_damage(store, damaged, ValueError("The bytes changed."), verifier="test")
        rerun = jobs.admit_plan(
            service.folders, settled, run_keys=keys, token=token("damaged"),
        )
        admitted = [item.job_id for item in rerun.items if item.disposition == "admitted"]
        assert figure.request_id in {job_row(inline_host, job_id)["request"] for job_id in admitted}
