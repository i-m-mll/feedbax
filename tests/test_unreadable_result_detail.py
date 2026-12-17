"""A result whose detail cannot be read has one status, in every process and every reader, until it reads again."""

from collections.abc import Iterator
from contextlib import contextmanager
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from feedbax import result_accounts
from feedbax.bin.project_commands import run_project_command
from feedbax.persistence import evaluation_subject
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.store_check import check_store
from feedbax.persistence.store_damage import damage_records
from feedbax.web.app import create_app
from tests.support.host import wait_until
from tests.support.object_memo import in_host_process
from tests.support.populated_project import NAME, SMALL
from tests.support.studio_costs import URL, _plan, studio

_EVALUATE = "evaluate-0"
_ANALYSIS = "velocity-analysis-0"


@pytest.fixture(autouse=True)
def _host_root(monkeypatch, inline_host):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))


class _Unreadable:
    """Manifests that this code cannot read, though their bytes are sound: a format it no longer reads."""

    def __init__(self, monkeypatch) -> None:
        self.manifests: set[str] = set()
        original = evaluation_subject.read_success_evaluation

        def read(store, success):
            if success.evaluation_manifest.sha256 in self.manifests and not in_host_process():
                raise ValueError("The Evaluate manifest has a format this code does not read.")
            return original(store, success)

        monkeypatch.setattr(evaluation_subject, "read_success_evaluation", read)


def _command(client: TestClient, root: Path, *arguments: str) -> tuple[int, dict]:
    out = io.StringIO()
    code = run_project_command(
        client.app.state, [*arguments, "--json"], cwd=root / NAME, environment={}, stdout=out, stderr=io.StringIO(),
    )
    return code, json.loads(out.getvalue())


def _status(client: TestClient, root: Path) -> str:
    """The Evaluate's status in `feedbax status`."""
    code, reply = _command(client, root, "status", ".")
    assert code == 0, reply
    (row,) = (row for row in reply["window_map"]["rows"] if row["key"]["step"] == _EVALUATE)
    return row["status"]


def _shown(client: TestClient) -> dict:
    """The Evaluate's row in the window map: its status and its result's standing."""
    window = _plan(client, None)
    (row,) = (row for row in window["evaluations"] if row["key"]["step"] == _EVALUATE)
    return row


def _detail(client: TestClient) -> dict:
    """The detail of the Evaluate's results, as a window that shows its run reads it."""
    revision = client.post(URL + "/op/readProject", json={}).json()["revision"]
    response = client.post(f"{URL}/run-details", json={"revision": revision, "keys": [{
        "variant": "default", "step": _EVALUATE, "row": "default",
    }]})
    assert response.status_code == 200, response.text
    (run,) = response.json()["runs"]
    return run


@contextmanager
def _new_backend(root: Path) -> Iterator[TestClient]:
    """A backend of the same Studio home that has read nothing."""
    result_accounts._store_accounts.cache_clear()
    with TestClient(create_app(projects_dir=root, automatic_run="off")) as client:
        yield client


def test_an_unreadable_detail_gives_one_status_in_every_reader_and_process_and_reuse_runs_it_again(
    tmp_path, monkeypatch,
):
    """Caught: a detail failure kept by one process, so `feedbax status` says succeeded until a window has shown the
    result, then corrupt, and a new backend says succeeded again and reuses it."""
    unreadable = _Unreadable(monkeypatch)
    with studio(tmp_path, SMALL) as (client, store, _):
        shown = _shown(client)
        made = shown["result"]["job_id"]
        unreadable.manifests.add(shown["result"]["receipt"]["manifest_sha256"])
        result_accounts._store_accounts.cache_clear()

        assert _detail(client).get("result") is None
        seen = {"window": _shown(client)["status"], "status": _status(client, tmp_path)}
        with _new_backend(tmp_path) as backend:
            seen |= {"new status": _status(backend, tmp_path), "new window": _shown(backend)["status"]}
            assert set(seen.values()) == {"corrupt"}, seen

            code, reply = _command(backend, tmp_path, "run", ".", _EVALUATE)
            assert code == 0, reply
            _remade(backend, made)


def _remade(client: TestClient, made: str) -> dict:
    """The Evaluate's row once a new result has replaced ``made``."""
    return wait_until(lambda: (row := _shown(client))["status"] == "succeeded" and row["result"]["job_id"] != made and row)


def test_a_run_of_a_reader_runs_an_unreadable_producer_again_in_the_same_submission(tmp_path, monkeypatch):
    """Caught: admission reuses a producer whose detail it has not read, and its reader is refused when it opens it."""
    unreadable = _Unreadable(monkeypatch)
    with studio(tmp_path, SMALL) as (client, store, _):
        shown = _shown(client)
        made = shown["result"]["job_id"]
        unreadable.manifests.add(shown["result"]["receipt"]["manifest_sha256"])
        with _new_backend(tmp_path) as backend:
            code, reply = _command(backend, tmp_path, "run", ".", _ANALYSIS, "--again")
            assert code == 0, reply
            _remade(backend, made)
            assert _status(backend, tmp_path) == "succeeded"


def test_a_store_check_keeps_an_unreadable_detail_recorded_until_it_reads(tmp_path, monkeypatch):
    """Caught: a check whose byte read clears the record of a detail that still cannot be read, or one that never
    clears it once the detail reads again."""
    unreadable = _Unreadable(monkeypatch)
    with studio(tmp_path, SMALL) as (client, store, _):
        shown = _shown(client)
        attempt = shown["result"]["job_id"]
        manifest = shown["result"]["receipt"]["manifest_sha256"]
        unreadable.manifests.add(manifest)
        provider = ImmutableArtifactBlobProvider(store)

        for check in (lambda: check_store(provider, attempt=attempt), lambda: check_store(provider)):
            report = check()
            assert report.findings and report.findings[0].code == "damaged_object", report
            assert {record.expected.sha256 for record in damage_records(provider)} == {manifest}
        assert _status(client, tmp_path) == "corrupt"

        unreadable.manifests.clear()
        assert not check_store(provider, attempt=attempt).findings
        assert not damage_records(provider)
        assert _status(client, tmp_path) == "succeeded" and _shown(client)["result"]["job_id"] == attempt


def test_a_detail_whose_read_failed_is_read_again_by_the_next_request(tmp_path, monkeypatch):
    """Caught: a detail failure caused by a failed Store read is kept or recorded, so a passing fault leaves the
    result unshown or corrupt."""
    failing = [True]
    original = ImmutableArtifactBlobProvider.get_object
    with studio(tmp_path, SMALL) as (client, store, _):
        manifest = _shown(client)["result"]["receipt"]["manifest_sha256"]
        result_accounts._store_accounts.cache_clear()

        def get_object(self, ref, **options):
            if failing[0] and getattr(ref, "sha256", None) == manifest and not in_host_process():
                failing[0] = False
                raise PermissionError("The Store could not be read.")
            return original(self, ref, **options)

        monkeypatch.setattr(ImmutableArtifactBlobProvider, "get_object", get_object)
        first = _detail(client)
        assert not failing[0] and first.get("result") is None
        assert _shown(client)["status"] == "succeeded" and _detail(client).get("result") is not None
        assert not damage_records(ImmutableArtifactBlobProvider(store))
