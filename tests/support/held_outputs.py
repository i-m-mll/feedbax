"""Builders shared by the tests of held outputs."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import pytest
from fastapi.testclient import TestClient

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import NotKeptProduct
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import CannotRun
from feedbax.examples import load_shipped_projects
from feedbax.host import HostClient, light_worker
from feedbax.persistence import artifact_custody
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.planner.project_plan import RunKey
from feedbax.web.app import create_app
from feedbax.web.services.project_plan import admit_run_selection
from feedbax.validity.admission import LONG_RUN_THRESHOLD
from tests.support.checked_runs import whole_train_runs
from tests.support.host import ended, token
from tests.support.project_report_plan import report_project
from tests.support.saved_project import save_project

PRODUCER, READER, LAST = "align", "summarize", "spread"


def _definition(producer_kept: bool, *, chain: bool = False, later: bool = False, twin: bool = False) -> dict:
    """An Evaluate whose states an Analyze aligns (the producer) and then summarizes (its reader). With ``chain``, the
    summary is not kept either, and a third node reads it; with ``later``, the summary is not kept and a node of
    another step, ``later``, reads it; with ``twin``, a second Analyze `twin` of the same Analysis document reads a
    second Evaluate, `twin-baseline`."""
    definition = report_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    shipped = load_shipped_projects()["point-mass-reaching"].model_dump(mode="json", by_alias=True, exclude_unset=True)
    task = shipped["documents"]["simple-reaches-task"]
    authored = task["payload"]["validation_trials"]
    task["payload"]["validation_trials"] = {"left": authored["trial-1"], "right": authored["trial-2"]}
    task["payload"]["fixed_steps"] = 8
    task["payload"]["epochs"]["move"]["end"]["length"] = "8 st"
    definition["documents"] = {
        "point-mass": shipped["documents"]["point-mass"], "task": task,
        "velocity-analysis": definition["documents"]["velocity-analysis"],
    }
    del definition["documents"]["velocity-analysis"]["payload"]["views"]
    if not producer_kept:
        definition["documents"]["velocity-analysis"]["payload"]["operations"][PRODUCER]["keep"] = False
    if chain:
        operations = definition["documents"]["velocity-analysis"]["payload"]["operations"]
        operations[READER]["keep"] = False
        operations[LAST] = {
            "label": "Spread", "operation": "feedbax.summarize",
            "params": {"variable": "mean", "over": ["state_time"], "ddof": 1},
            "inputs": {"dataset": {"element": READER, "product": "summary"}},
        }
    if later:
        analysis = definition["documents"]["velocity-analysis"]
        analysis["payload"]["operations"][READER]["keep"] = False
        definition["documents"]["spread-analysis"] = {
            "label": "Spread analysis", "schema": analysis["schema"],
            "payload": {
                "operations": {LAST: {
                    "label": "Spread", "operation": "feedbax.summarize",
                    "params": {"variable": "mean", "over": ["state_time"], "ddof": 1},
                    "inputs": {"dataset": {"input": "summary"}},
                }},
                "inputs": {"summary": {"kind": "dataset"}},
            },
        }
    definition["steps"] = {
        **({"later": {
            "kind": "analyze", "label": "Later", "base": {"document": "spread-analysis"},
            "inputs": {"summary": {"step": "analyze", "element": READER, "product": "summary"}},
        }} if later else {}),
        "analyze": definition["steps"]["analyze"],
        "baseline": {
            "label": "Baseline",
            "kind": "evaluate",
            "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": {
                "seed": 17, "trial_policy": "paired", "variation": [],
                "trial_set": {"kind": "every_condition"}, "input_bindings": {"target_pos": "target_pos"},
            }}},
            "inputs": {
                "subject": {"kind": "initial_model", "source": {"document": "point-mass"}},
                "task": {"kind": "task", "source": {"document": "task"}},
            },
        },
    }
    if twin:
        definition["steps"]["twin"] = definition["steps"]["analyze"] | {"label": "Twin", "inputs": {"states": {"step": "twin-baseline"}}}
        baseline = definition["steps"]["baseline"]
        definition["steps"]["twin-baseline"] = baseline | {
            "label": "Twin baseline",
            "base": {"inline": baseline["base"]["inline"] | {"params": baseline["base"]["inline"]["params"] | {"seed": 18}}},
        }
    return definition


@pytest.fixture
def reader_fails(monkeypatch):
    """While the returned set holds ``True``, the reader fails after reading its input."""
    failing = {True}
    original = light_worker.run_operation

    def run_operation(operation, *args, **kwargs):
        result = original(operation, *args, **kwargs)
        if failing and operation.key == "feedbax.summarize":
            raise CannotRun("/inputs/dataset", "Failing on purpose.")
        return result

    monkeypatch.setattr(light_worker, "run_operation", run_operation)
    return failing


@pytest.fixture
def evaluate_reader_fails(monkeypatch):
    """While the returned set holds ``True``, the Evaluate's reader fails after reading its input."""
    failing = {True}
    original = light_worker.run_operation

    def run_operation(operation, *args, **kwargs):
        result = original(operation, *args, **kwargs)
        if failing and operation.key != "feedbax.summarize":
            raise CannotRun("/inputs/states", "Failing on purpose.")
        return result

    monkeypatch.setattr(light_worker, "run_operation", run_operation)
    return failing


@pytest.fixture
def own_host(tmp_path) -> Iterator[HostClient]:
    """An inline Host of the test's own, for a test whose admission counts every byte its Host holds: the shared Host
    also holds what other tests' failed readers left."""
    from tests.support.inline_host import inline_host_at

    with inline_host_at((tmp_path / "host").resolve()) as host:
        yield host


@dataclass
class Session:
    host: HostClient
    client: TestClient
    project: str
    store: ImmutableArtifactBlobProvider

    def submit(
        self, name: str, *, again_baseline: bool = False, steps: tuple[str, ...] = ("baseline", "analyze"),
    ) -> dict[str, dict]:
        """Run ``steps``, the Evaluate again if ``again_baseline``, and return each settled job by its request. A run
        reused when it was admitted has no job."""
        return self.settle(self.admit(name, again_baseline=again_baseline, steps=steps))

    def admit(
        self, name: str, *, again_baseline: bool = False, steps: tuple[str, ...] = ("baseline", "analyze"),
    ) -> dict:
        """Admit ``steps``, the Evaluate again if ``again_baseline``, and return the submission."""
        response = self.client.post(f"/api/projects/{self.project}/op/readProject", json={})
        assert response.status_code == 200, response.text
        revision = response.json()["revision"]
        assert not whole_train_runs(self.client, self.project, revision)["window_map"]["problems"]
        keys = [RunKey("default", step, "default") for step in steps]
        state = self.client.app.state
        submission = admit_run_selection(
            state.project_plan.read(self.project, revision=revision, steps={(key.variant, key.step) for key in keys}),
            keys, state.project_folders, state.job_service, token=token(f"{self.project}-{name}"), long_run=LONG_RUN_THRESHOLD, named=keys,
            again=keys[:1] if again_baseline else (),
        )
        return submission.model_dump(mode="json")

    def admit_automatic(self, name: str, step: str) -> dict:
        """Admit the row of ``step`` as maintenance's automatic run would, and return the submission."""
        state = self.client.app.state
        revision = self.client.post(f"/api/projects/{self.project}/op/readProject", json={}).json()["revision"]
        admission = state.job_service.admit_plan(
            state.project_folders,
            state.project_plan.read(self.project, revision=revision, steps={("default", step)}).settled,
            run_keys=[RunKey("default", step, "default")], token=token(f"{self.project}-{name}"), automatic=True,
        )
        return admission.model_dump(mode="json")

    def edit(self, path: str, value: object) -> None:
        """Change the analysis document at ``path``."""
        revision = self.client.post(f"/api/projects/{self.project}/op/readProject", json={}).json()["revision"]
        response = self.client.patch(f"/api/projects/{self.project}", json={
            "revision": revision, "address": {"kind": "document", "id": "velocity-analysis"},
            "patches": [{"op": "replace", "path": path, "value": value}],
        })
        assert response.status_code == 200, response.text

    def succeeded(self) -> set[str]:
        return {job["id"] for job in self.host.jobs() if job["state"] == "succeeded"}

    def settle(self, submission: dict) -> dict[str, dict]:
        host = self.host
        jobs = {}
        for item in submission["items"]:
            if item["job_id"] is None:
                continue
            job = ended(host, item["job_id"])
            jobs[job["request"]] = job
        return jobs

    def element(self, jobs: dict[str, dict], operation: str) -> dict:
        (job,) = (job for job in jobs.values() if job["data"]["label"].endswith(operation.capitalize()))
        return job

    def produced(self, job: dict) -> NotKeptProduct:
        view = SuccessView(self.store)
        ref = view.attempt_ref(job["id"])
        assert ref is not None
        ((product,),) = view.read_receipt(ref).products.values()
        assert isinstance(product, NotKeptProduct)
        return product

    def shown(self, operation: str) -> tuple[dict, list[dict]]:
        """The plan's row of the Analyze element ``operation``, and the plan's Problems."""
        revision = self.client.post(f"/api/projects/{self.project}/op/readProject", json={}).json()["revision"]
        window = whole_train_runs(self.client, self.project, revision)["window_map"]
        (request,) = (
            request for element in window["analysis_elements"] if element["name"] == operation
            for request in element["requests"]
        )
        return request, window["problems"]

    def again(self, name: str) -> dict[str, dict]:
        """Run the Analyze again, and return each settled job by its request."""
        response = self.client.post(f"/api/projects/{self.project}/train-runs", json={
            "revision": self.client.post(f"/api/projects/{self.project}/op/readProject", json={}).json()["revision"],
            "token": token(f"{self.project}-{name}"),
            "run_keys": [{"variant": "default", "step": "analyze", "row": "default"}], "again": True,
        })
        assert response.status_code == 202, response.text
        return self.settle(response.json())

    def held(self, product: NotKeptProduct) -> bool:
        """Whether the Host holds ``product`` for this session's Store: the shared Host may hold equal bytes for
        another test's."""
        path = self.host.root / "held" / artifact_custody.content_object_relative_path(product.recorded.sha256)
        return path.exists() and any(product.recorded.sha256 in held for held in self._held_requests().values())

    def holds(self, request: str) -> bool:
        """Whether the Host holds an output of ``request`` for this session's Store. A held object's path is no
        witness: the shared Host may hold equal bytes for another test's Store."""
        return request in self._held_requests()

    def _held_requests(self) -> dict[str, dict[str, int]]:
        with closing(sqlite3.connect(f"file:{self.host.root / 'host.sqlite'}?mode=ro", uri=True)) as db:
            requests = [request for (request,) in db.execute(
                "SELECT DISTINCT request FROM held_outputs WHERE store_id=?", (self.store.store_id,),
            )]
        return self.host.jobs_snapshot(requests=requests, held_store=self.store.store_id)["held"]

    def in_store(self, product: NotKeptProduct) -> bool:
        return self.store.object_path(ContentObjectRef((product.recorded.sha256, product.recorded.size))).exists()


@contextmanager
def _session(
    tmp_path: Path, host: HostClient, monkeypatch, project: str = "held", *, producer_kept: bool = False,
    chain: bool = False, later: bool = False, twin: bool = False, definition: dict | None = None,
):
    """A Studio over a new project whose producer is not kept, unless ``producer_kept``; or over ``definition``."""
    monkeypatch.setenv("FEEDBAX_HOST_ROOT", str(host.root))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    if definition is None:
        definition = _definition(producer_kept, chain=chain, later=later, twin=twin)
    save_project(tmp_path / project, Project.model_validate(definition))
    with TestClient(create_app(projects_dir=tmp_path, automatic_run="off")) as client:
        yield Session(host, client, project, ImmutableArtifactBlobProvider(tmp_path / project / "results"))
