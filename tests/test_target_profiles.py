from dataclasses import asdict
from hashlib import sha256
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.canonical_json import canonical_json_v2_bytes
from feedbax.contracts.execution_target import LOCAL_TARGET, CloseWhenIdle, SessionTarget, SessionTargetProfile
from feedbax.contracts.project import Project
from feedbax.planner.project_plan import RunKey
from feedbax.host import HostDefect
from feedbax.orchestration.session import KeepOpen, SessionRequest
from feedbax.orchestration.targets import TargetRegistry
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.committed import CommittedResults
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.store_sync import collect_success
from feedbax.web.app import create_app
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.session_venue import ENVIRONMENT, LocalVenueProvider
from tests.support.saved_project import save_project
from tests.support.canonical_evaluate_admission import managed_evaluation_definition
from tests.support.host import token, wait_until
from tests.support.application_registry import application_registries


def test_unprofiled_session_request_keeps_its_saved_identity():
    saved = {
        "id": str(uuid4()), "target": "local-rehearsal", "resources": {"compute": 1},
        "environment": ENVIRONMENT, "lifecycle": {"kind": "keep-open"}, "maximum_microusd": 10,
    }
    original_bytes = canonical_json_v2_bytes(saved)
    restored = SessionRequest.model_validate_json(original_bytes)
    assert canonical_json_v2_bytes(restored.model_dump(mode="json")) == original_bytes
    assert restored.digest == sha256(original_bytes).hexdigest()
    named = restored.model_copy(update={"profile": "demo"})
    assert named.digest != restored.digest and named.placement.profile == "demo"


def test_target_catalog_and_default_saved_submission_share_one_contract(tmp_path, inline_host, monkeypatch):
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(inline_host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    inline_host.policy(compute=1)
    root = tmp_path / "projects"
    folders = ProjectFolderService(root, application_registries())
    save_project(folders.root / "reaching", Project.model_validate(managed_evaluation_definition()))
    provider = LocalVenueProvider(tmp_path / "venue")
    ready = SessionTargetProfile(
        kind="session", id="demo", label="Demo venue", driver=provider.target, resources={"compute": 1},
        lifecycle=KeepOpen(kind="keep-open"), maximum_microusd=1000,
    )
    idle = ready.model_copy(update={"id": "idle", "lifecycle": CloseWhenIdle(kind="close-when-idle", seconds=30)})
    missing = ready.model_copy(update={"id": "missing", "driver": "unregistered"})
    registry = TargetRegistry((ready, idle, missing), (provider,))
    catalog = registry.catalog(kinds=("train",), session_submission=True)
    assert catalog.targets[1].availability.state == "ready"
    assert len(registry.catalog(kinds=("report",), session_submission=True).targets) == 1
    observed = registry.catalog(
        kinds=("train",), session_submission=True,
        unreachable={provider.target: "The provider did not answer."},
    )
    assert [entry.availability.state for entry in observed.targets] == ["ready", "unreachable", "off", "off"]

    key = RunKey("default", "train", "default")
    before = folders.read_plan("reaching", revision=None)
    original = next(run.request_id for run in before.plan.runs if run.key == key)

    with TestClient(create_app(projects_dir=root, targets=registry)) as client:
        catalog_response = client.get("/api/orchestration/targets", params={"kind": "train"})
        assert catalog_response.status_code == 200, catalog_response.text
        catalog_value = catalog_response.json()
        assert catalog_value["default"] == "local"
        options = {entry["profile"]["id"]: entry for entry in catalog_value["targets"]}
        assert options["local"]["availability"] == {"state": "ready"}
        unknown = client.get("/api/orchestration/targets", params={"kind": "unknown"})
        assert unknown.status_code == 500 and set(unknown.json()) == {"defect"}

        url = "/api/projects/reaching/train-runs"
        request = {"revision": before.revision, "run_keys": [asdict(key)], "token": token("placement-test")}
        denied = client.post(url, json=request | {"target": "missing"})
        assert denied.status_code == 409 and "approve" in denied.text
        assert inline_host.jobs(project=before.project_id) == []
        response = client.post(url, json=request)
        assert response.status_code == 202, response.text
        submission = response.json()
        assert submission["target"] == LOCAL_TARGET.model_dump(mode="json")
        assert client.post(url, json=request | {"target": "local"}).json() == submission
        job_id = submission["items"][0]["job_id"]

        service = client.app.state.job_service
        remote = SessionTarget(kind="session", profile="demo", driver=provider.target, session_id=uuid4())
        with pytest.raises(HostDefect):
            service.admit_plan(folders, before, run_keys=(key,), token=token("wrong-host"), placement=remote)

        def finished():
            (job,) = inline_host.jobs(project=before.project_id, job_id=job_id)
            return job if job["outcome"] is not None else None

        job = wait_until(finished)
        assert job["state"] == "succeeded", job["outcome"]
        assert job["request"] == original and job["data"]["target"] == submission["target"]
        activity = client.get("/api/jobs", params={"project": before.project_id}).json()["jobs"]
        assert activity[0]["target"] == submission["target"]

    store = ImmutableArtifactBlobProvider(before.store_path)
    ref = ContentObjectRef.model_validate(job["outcome"]["store_success"])
    receipt = SuccessView(store).read_receipt(ref)
    assert receipt.target == LOCAL_TARGET and receipt.request.id == original
    other = ImmutableArtifactBlobProvider(tmp_path / "wrong-collection")
    with pytest.raises(ValueError, match="expected execution target"):
        collect_success(store, other, ref, attempt=job_id, request_id=original, expected_target=remote)
    assert not CommittedResults(other).attempt_refs()
