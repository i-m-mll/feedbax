"""Read many saved results without reading them again, and without keeping a stale answer."""

from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from feedbax import result_accounts
from feedbax.application.bundle import new_application_registry_bundle
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import AttemptProvenance, CodeTrace, ReceiptEvidence, SourcePath, SourceSnapshot
from feedbax.contracts.effective_success import Product
from feedbax.contracts.jobs import JobReceipt, JobStatus
from feedbax.contracts.receipt_validity import CheckOutcome, ValidityAssessment, ValidityCheckEvidence
from feedbax.contracts.report_document import ReportDocument, ReportText
from feedbax.contracts.request_identity import encode_request
from feedbax.contracts.request_refs import ContentRef
from feedbax.contracts.request_specs import ReportRequestSpec
from feedbax.host import HostError
from feedbax.host.records import JobsSnapshot
from feedbax.jobs import PlanJobReader
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView, store_request
from feedbax.persistence.evidence import stage_evidence, store_execution_evidence
from feedbax.persistence.receipt_validity import record_validity
from feedbax.persistence.store_damage import record_damage
from feedbax.validity.project_admission import ProjectValidity
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.host import job_row, token, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from web.e2e.studio.fixtures.report_task_names import report_task_names_project


@pytest.fixture
def host(inline_host):
    return inline_host

_OBSERVED: list[Counter[str]] = []


def _observe_open(event: str, args: tuple) -> None:
    """Count an open by this process's own code; the threads of an `inline_host` stand for the Host's process."""
    if (
        _OBSERVED and event == "open" and isinstance(args[0], str)
        and not threading.current_thread().name.startswith("inline-")
    ):
        _OBSERVED[-1][Path(args[0]).name] += 1


sys.addaudithook(_observe_open)


@contextmanager
def opened_objects(store: ImmutableArtifactBlobProvider):
    """Count every open of a file under the Store's objects, whichever code opens it."""
    opens: Counter[str] = Counter()
    _OBSERVED.append(opens)
    try:
        yield opens
    finally:
        _OBSERVED.remove(opens)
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

    def evidence(self, attempt: str, prefixes: tuple[ContentObjectRef, ...]) -> ReceiptEvidence:
        started = datetime(2026, 1, 1, tzinfo=UTC)
        return ReceiptEvidence(
            attempt=attempt, trace=self.trace.model_copy(update={"prefixes": prefixes}),
            provenance=AttemptProvenance(
                feedbax_commit="witness", feedbax_dirty=False, lock_sha256=None, platform="cpu",
                started_at=started, ended_at=started + timedelta(hours=1),
            ),
        )

    def publish(self, attempt: str, title: str):
        report = ReportDocument(title=title, blocks=(ReportText(markdown=title),))
        request = store_request(self.store, encode_request(ReportRequestSpec(document=report), {}))
        blob = self.store.store_object(attempt.encode())
        staged = stage_evidence(self.store, self.evidence(attempt, (self.prefix,)))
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
            "project": "reports", "continues": None, "edges": [], "progress": None, "phase": None,
            "data": {"manifest_root": str(self.store.root)},
            "outcome": {
                "receipt": receipt.model_dump(mode="json"), "store_success": result.ref.model_dump(mode="json"),
            },
        }

    def read(self):
        host = SimpleNamespace(
            jobs_snapshot=lambda **_: JobsSnapshot(cursor=1, oldest_cursor=0, jobs=self.jobs),
        )
        reader = PlanJobReader(host, registries=new_application_registry_bundle())
        reads = reader.open_store(self.store.root, self.project)
        attempts = reader.read_plan_attempts(
            project="reports", store=self.store.root, requests=self.requests,
            project_root=self.project, reads=reads,
        ).by_request
        reads.view.finish_project_read()
        return attempts


@pytest.fixture
def reports(tmp_path):
    result_accounts._store_accounts.cache_clear()
    return _SavedReports(tmp_path)


def test_results_that_share_a_prefix_read_it_once_and_a_second_read_opens_no_object(reports, monkeypatch):
    """Reading results again must not cost more as a project saves more of them."""
    views = []
    built = SuccessView.__init__
    monkeypatch.setattr(SuccessView, "__init__", lambda self, store: (views.append(self), built(self, store))[1])

    with opened_objects(reports.store) as first:
        before = reports.read()
    assert first[reports.store.object_path(reports.prefix).name] == 1
    assert len(views) == 1
    assert [row.job_id for row in before[reports.first.receipt.request.id]] == ["first", "second"]

    with opened_objects(reports.store) as second:
        assert reports.read() == before
    assert not second


def _edit_source(reports):
    reports.source.write_text("def used(): return 2\n")


def _change_lock(reports):
    reports.lock.write_text('[[package]]\nname = "numpy"\nversion = "2.0"\n')


def _record_check(reports):
    """Record that a Check could not compare the result."""
    view = SuccessView(reports.store)
    conditions = ProjectValidity(
        reports.project, new_application_registry_bundle(),
    ).inspect(view, reports.other).conditions
    record_validity(reports.store, reports.other.receipt.request.id, ValidityAssessment(
        receipt=reports.other.ref, conditions=conditions, assessed_at=datetime.now(UTC),
        evidence=ValidityCheckEvidence(code=CheckOutcome(outcome="unavailable", detail="No replay start.")),
    ))


def _publish_again(reports):
    reports.publish("newest", "Other")


def _remove_evidence(reports):
    reports.store.object_path(reports.other.receipt.evidence).unlink()


def _record_damage(reports):
    product, = reports.other.receipt.products["report"]
    ref = ContentObjectRef((product.content.sha256, product.content.size))
    with reports.store._exclusive_lock():
        record_damage(reports.store, ref, ValueError("The bytes changed."), verifier="test")


@pytest.mark.parametrize(("earlier", "change", "expected"), [
    (None, _edit_source, ("other", JobStatus.SUCCEEDED, "stale")),
    (None, _change_lock, ("other", JobStatus.SUCCEEDED, "current")),
    (_edit_source, _record_check, ("other", JobStatus.SUCCEEDED, "stale")),
    (None, _publish_again, ("newest", JobStatus.SUCCEEDED, "current")),
    (None, _remove_evidence, ("other", JobStatus.CORRUPT, None)),
    (None, _record_damage, ("other", JobStatus.CORRUPT, None)),
])
def test_a_process_that_has_read_before_replies_like_a_new_one_after_a_change(reports, earlier, change, expected):
    """A change to anything the answer depends on must show in the next read."""
    request = reports.other.receipt.request.id
    (other,) = reports.read()[request]
    assert other.validity.state == "current"
    if earlier is not None:
        earlier(reports)
    before = reports.read()

    change(reports)
    warm = reports.read()
    result_accounts._store_accounts.cache_clear()
    assert warm == reports.read()
    assert warm != before
    (row,) = warm[request]
    assert (row.job_id, row.status, row.validity and row.validity.state) == expected


def test_a_figure_read_and_a_run_read_only_the_results_they_need(host, tmp_path, monkeypatch):
    """One product must not cost a whole Plan read, and a Run must not read a result once per request."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    _save_project(ProjectFolderService(tmp_path), "reports", report_task_names_project())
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
            for job in host.jobs() if job["data"].get("manifest_root") == str(store.root)
        ]

    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        service = client.app.state.project_plan
        revision = expect(client.get(path)).json()["revision"]

        def run(label, steps):
            items = expect(client.post(f"{path}/train-runs", json={
                "revision": revision, "token": token(label),
                "run_keys": [{"variant": "default", "step": step, "row": "default"} for step in steps],
            }), 202).json()["items"]
            for item in items:
                if item["disposition"] == "admitted":
                    job = wait_until(lambda: (
                        row if (row := job_row(host, item["job_id"])) and row["outcome"] is not None else None
                    ))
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
            with opened_objects(store) as opens:
                expect(client.get(url))
            assert opens.keys() & receipts == {name(receipt(shown.job_id)[0])}

        settled = service.folders.read_plan("reports", revision=revision)
        keys = tuple(row.key for row in settled.plan.rows)
        evidence = {name(SuccessView(store).read_receipt(ref).evidence) for ref in committed_receipts}
        jobs = service.jobs
        result_accounts._store_accounts.cache_clear()
        with opened_objects(store) as opens:
            reused = jobs.admit_plan(
                service.folders, settled, run_keys=keys, token=token("reuse"), reuse_completed=True,
            )
        assert {item.disposition for item in reused.items} == {"reused"}
        assert {opened: opens[opened] for opened in receipts | evidence} == dict.fromkeys(receipts | evidence, 1)

        product, = receipt(figure.job_id)[1].products["figure"]
        damaged = ContentObjectRef((product.content.sha256, product.content.size))
        admit = jobs._admit
        refused = []

        def damage_first(*args):
            if not refused:
                with store._exclusive_lock():
                    record_damage(store, damaged, ValueError("The bytes changed."), verifier="test")
            try:
                return admit(*args)
            except HostError as error:
                refused.append(error.code)
                raise

        monkeypatch.setattr(jobs, "_admit", damage_first)
        rerun = jobs.admit_plan(
            service.folders, settled, run_keys=keys, token=token("damaged"), reuse_completed=True,
        )
        assert refused == ["admission_changed"]
        admitted = [item.job_id for item in rerun.items if item.disposition == "admitted"]
        assert figure.request_id in {job_row(host, job_id)["request"] for job_id in admitted}
