"""An Analyze operation drives a Model input that the Model's producer left to its default."""

import jax
import numpy as np

from feedbax.analysis.operations import OperationRegistry
from feedbax.application.composition import load_application
from feedbax.cli import main
from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.effective_success import BoundMember
from feedbax.contracts.model_input import encode_document_input
from feedbax.contracts.project import Project
from feedbax.host.light_jobs import dataset_member
from feedbax.host.operation_runtime import run_operation
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.dataset import open_stored_dataset
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.model_input import model_product_source
from feedbax.planner.project_plan import compile_project
from feedbax.plugins.declarations import DistributionSource, callable_declaration
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support import driven_probe
from tests.support.host import host_home, wait_until
from tests.test_canonical_evaluate_admission import _save_project
from tests.test_managed_dynamics_operations import _dynamics_project

_OPERATION = "driven_probe.driven_rollout"
_PLAIN = "driven_probe.plain_rollout"


def _project(*, task_drives: bool) -> dict:
    """Point-mass reaches whose supervised Train leaves the target input at its default, then a driving Analyze."""
    raw = _dynamics_project()
    train = raw["steps"]["train"]["base"]["inline"]
    train["settings"]["optimizer"]["learning_rate"]["value"] = 0.01
    raw["documents"]["point-mass"]["payload"]["ports"]["inputs"]["target_pos"]["default"] = {"value": [0.0, 0.0]}
    if not task_drives:
        del raw["documents"]["simple-reaches-task"]["payload"]["signals"]["target_pos"]
    raw["steps"]["analyze"]["inputs"].pop("states")
    raw["documents"]["dynamics-analysis"]["payload"] = {
        "inputs": {"model": {"kind": "model"}, "task": {"kind": "task"}},
        "operations": {"probe": {
            "label": "Probe", "operation": _OPERATION,
            "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
        }},
    }
    del raw["steps"]["rollout"]
    return raw


def test_plan_refuses_a_driven_input_that_the_task_also_drives():
    operations = OperationRegistry()
    operations.register_declaration(
        driven_probe.driven_rollout, callable_declaration(driven_probe.driven_rollout), key=_OPERATION,
        source=DistributionSource("driven-probe", "driven-probe", "1"),
    )
    plan = compile_project(Project.model_validate(_project(task_drives=True)), operations=operations)
    (problem,) = [problem for problem in plan.diagnostics if problem.step == "analyze"]
    assert (problem.element, problem.path) == ("probe", "payload.operations.probe.inputs.task")
    plan = compile_project(Project.model_validate(_project(task_drives=False)), operations=operations)
    assert not plan.diagnostics, plan.diagnostics


def _run_analysis(raw, request, bundle, tmp_path, monkeypatch):
    """Train and analyze ``raw`` through `feedbax run`; the Store and the Analyze job's receipt."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    host = request.getfixturevalue("inline_host")
    monkeypatch.setenv("FEEDBAX_HOME", str(host_home(host)))
    host.policy(compute=1, light=1)
    projects = tmp_path / "projects"
    folders = ProjectFolderService(projects, operations=bundle.operations, training_methods=bundle.training_methods)
    _save_project(folders, "driven", Project.model_validate(raw))
    review = folders.read_plan("driven", revision=None)
    assert not review.plan.diagnostics, review.plan.diagnostics

    assert main(["run", str(projects / "driven")]) == 0
    jobs = wait_until(lambda: (
        jobs if (jobs := host.jobs(project=review.project_id)) and all(job["outcome"] for job in jobs) else None
    ))
    assert all(job["state"] == "succeeded" for job in jobs), [job["outcome"] for job in jobs]
    store = ImmutableArtifactBlobProvider(projects / "driven" / "results")
    (analyzed,) = [job for job in jobs if not job["request"].startswith("train:")]
    return store, SuccessView(store).read_success(ContentObjectRef.model_validate(analyzed["outcome"]["store_success"])).receipt


def _rerun_on_initial_model(receipt, store, operation, settings):
    """The receipt's operation rerun on the untrained Model of its checkpoint."""
    (model,) = receipt.inputs["model"]
    source, _ = model_product_source(model, artifacts=store)
    content, data = encode_document_input(source.initial)
    store.store_object(data)
    registry = load_application().bundle
    with jax.enable_x64(False):
        return run_operation(
            registry.operations.resolve(operation), settings,
            receipt.inputs | {"model": (BoundMember(key="model", content=content),)}, {},
            registry=registry, artifacts=store,
        )


def test_analyze_drives_an_input_of_a_trained_checkpoint(request, driven_probe_bundle, tmp_path, monkeypatch):
    store, receipt = _run_analysis(_project(task_drives=False), request, driven_probe_bundle, tmp_path, monkeypatch)
    with open_stored_dataset(store, dataset_member(receipt.products["positions"][0])) as trained:
        driven, defaulted = (np.asarray(trained.data(name)) for name in ("driven", "defaulted"))
    assert np.max(np.abs(driven - defaulted)) > 1e-6
    initial = _rerun_on_initial_model(receipt, store, _OPERATION, driven_probe.DrivenSettings())
    assert np.max(np.abs(np.asarray(initial.data("driven")) - driven)) > 1e-6


def test_an_operation_driving_nothing_reads_a_checkpoint_whose_train_drove_an_input(
    request, driven_probe_bundle, tmp_path, monkeypatch,
):
    raw = _project(task_drives=False)
    raw["steps"]["train"]["base"]["inline"]["method"] = "driven_probe.driving_gradient"
    raw["documents"]["dynamics-analysis"]["payload"]["operations"]["probe"]["operation"] = "driven_probe.plain_rollout_64"
    wires = raw["documents"]["point-mass"]["payload"]["interior"]["wires"]
    hand = {"owner": "component", "component": "hand-feedback", "port": "output"}
    wires["pack-hand"]["attachments"] = {"delay": {
        "kind": "delay", "delay": "2 st", "initial_source": {"kind": "wire", "source": hand},
    }}
    store, receipt = _run_analysis(raw, request, driven_probe_bundle, tmp_path, monkeypatch)
    with open_stored_dataset(store, dataset_member(receipt.products["positions"][0])) as trained:
        positions = np.asarray(trained.data("positions"))
    initial = _rerun_on_initial_model(receipt, store, _PLAIN, driven_probe.PlainSettings())
    assert np.max(np.abs(np.asarray(initial.data("positions")) - positions)) > 1e-6
