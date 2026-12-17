"""Saved update rules retain request identity and account for missing checkpoints."""

from functools import partial
from copy import deepcopy
import pytest

from feedbax.planner.project_plan import RunKey
from feedbax.contracts.effective_success import EvaluationSubjectValue, HeldTrainSubject, success_content_ref
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.array_container import ArrayContainerReader
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.store_sync import sync_store
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.contracts.manifest import canonical_manifest_path
from feedbax.contracts.project import Project
from feedbax.contracts.jobs import StudioSavedEvaluationRead
from feedbax.contracts.request_identity import decode_request, encode_request
from feedbax.contracts.request_refs import UpdateSeriesMember
from feedbax.contracts.refusal import JobMissing, Refused
from feedbax.host import progress
from feedbax.host.job_requests import sole_request
from feedbax.host.store import Store
from feedbax.jobs import JobService
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.saved_project import save_project
from tests.support.host import ended, admit, held_until_released, inline_job, job_row, restart, token, wait_until
from tests.support.finite_train import install_inline_finite_gate
from tests.support.host import no_guards, resume
from tests.support.saved_update_series import definition
from tests.support.application_registry import application_registries, new_application_registry_bundle


_SAVED = (0, 1, 3, 5, 7)
"""The updates the module's Train saves: its start, the two its rule lists, its cadence of five, and its last."""


def _ruled(rule):
    raw = definition(rule)
    raw["steps"]["train"]["base"]["inline"]["training_config"].update(
        n_batches=7, checkpoints=[{"at": 1}, {"at": 3}, {"every": 5}],
    )
    return raw


def _save_reader(folders, project, raw, store):
    """Save `raw` as `project` in `folders`, with its results in `store`."""
    save_project(folders.root / project, Project.model_validate(raw), store=str(store))


@pytest.fixture(scope="module")
def trained(module_inline_host, tmp_path_factory):
    """The module's Store, holding one succeeded Train of `_ruled`; each test saves its own project that reads it."""
    inline_host = module_inline_host
    root = tmp_path_factory.mktemp("trained-series")
    folders = ProjectFolderService(root / "projects", application_registries())
    _save_reader(folders, "series", _ruled([{"every": 2}]), root / "results")
    plan = folders.read_plan("series", revision=None)
    run = next(run for run in plan.plan.runs if run.kind == "train")
    jobs = JobService(inline_host, new_application_registry_bundle())
    (producer,) = jobs.admit_plan(folders, plan, run_keys=(run.key,), token=token("train")).items
    assert producer.disposition == "admitted"
    finished = wait_until(lambda: job_row(inline_host, producer.job_id, "succeeded"))
    return root / "results", plan, producer, finished


def test_update_series_expands_per_train_definition_without_store(tmp_path):
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    raw = definition([{"every": 2}])
    raw["steps"]["explicit"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["explicit"]["inputs"]["subject"]["checkpoint"] = [{"at": 4}, {"at": 1}]
    raw["steps"]["bounded"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["bounded"]["inputs"]["subject"]["checkpoint"] = [{"every": 2, "from": 3}]
    raw["steps"]["empty"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["empty"]["inputs"]["subject"]["checkpoint"] = [{"every": 5}]
    raw["steps"]["mixed"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["mixed"]["inputs"]["subject"]["checkpoint"] = [{"every": 2}, {"at": 1}]
    save_project(folders.root / "series", Project.model_validate(raw))
    plan = folders.read_plan("series", revision=None)
    assert not plan.store_path.exists()
    stored = (folders.root / "series/steps/bounded.json").read_text()
    assert '"from": 3' in stored and '"from_"' not in stored
    rows = {run.key.step: run for run in plan.plan.runs}
    for step, updates in (("baseline", (2, 4)), ("explicit", (1, 4)), ("bounded", (4,)), ("mixed", (1, 2, 4))):
        run = rows[step]
        payload = plan.plan.requests[run.request_id]
        decoded = decode_request(payload, plan.plan.documents.__getitem__)
        selector = decoded.inputs["subject"][0].reference.select
        assert isinstance(selector, UpdateSeriesMember)
        assert selector.updates == updates
        hand = run.dataset_port.variables["/v1/model/state/plant/effector~1position"]
        assert hand.dims == ("update", "condition", "trial", "state_time", "xy")
        assert hand.units == "m" and hand.quantity == "position" and hand.frame == "world"
        assert selector.rule == Project.model_validate(raw).steps[step].inputs["subject"].checkpoint
        assert decoded.inputs["subject"][0].reference.request_id == rows["train"].request_id
        assert encode_request(decoded.spec, decoded.inputs).data == payload
    assert {problem.step for problem in plan.plan.diagnostics} == {"empty"}
    assert all(problem.path == "inputs.subject.checkpoint" for problem in plan.plan.diagnostics)


def test_evaluate_series_reads_current_family_label_without_renaming_the_request(tmp_path):
    from unittest.mock import Mock

    from feedbax.contracts.jobs import JobReceipt, StudioEvaluationCheckpoint, StudioEvaluationObjectiveSeries
    from feedbax.persistence.canonical_evaluate import EvaluationResult
    from feedbax.validity.kept import KeptValidity

    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    raw = definition([{"at": 2}])
    family = raw["documents"]["objective"]["payload"]["terms"]["effort"]
    family["over"] = {"k": "0..1"}
    jobs = Mock(spec=JobService)
    jobs.registries = new_application_registry_bundle()
    jobs.kept_validity = KeptValidity()
    result = Mock(spec=EvaluationResult)
    jobs.read_evaluation_objective_attempt.return_value = result
    service = ProjectPlanService(folders, jobs)
    receipt = JobReceipt(manifest_id="record", manifest_sha256="1" * 64)
    checkpoint = StudioEvaluationCheckpoint(
        job_id="train", request_id="train-request", completed_updates=2, publication_cursor=1,
        transaction=receipt, transaction_root_sha256="2" * 64, binding_sha256="3" * 64,
    )
    requests = []
    for label in ("Effort family", "Renamed effort"):
        family["label"] = label
        save_project(folders.root / "series", Project.model_validate(raw))
        settled = folders.read_plan("series", revision=None)
        assert not settled.plan.diagnostics
        evaluate = next(run for run in settled.plan.runs if run.kind == "evaluate")
        requests.append(evaluate.request_id)
        result.objective_series.return_value = StudioEvaluationObjectiveSeries(
            job_id="evaluation", request_id=evaluate.request_id, receipt=receipt, lineage=["train"],
            condition=None, trials=["one"], seed=0, objective="4" * 64, requested=[2], gaps=[],
            points=[{"checkpoint": checkpoint, "total": 1, "terms": [
                {"path": "/effort", "name": "effort", "value": 1, "coverage": 1},
            ]}],
        )
        read = StudioSavedEvaluationRead(
            revision=settled.revision, key={"variant": evaluate.key.variant, "step": evaluate.key.step, "row": evaluate.key.row},
            job_id="evaluation",
        )
        curve = service.evaluation_objective("series", read)
        (term,) = curve.points[0].terms
        assert (term.path, term.name, term.value) == ("/effort", label, 1)
        decoded = result.objective_series.call_args.kwargs["objective"]
        assert [(member.id, member.family, member.name) for member in decoded.terms] == [
            ("effort-0", "effort", None), ("effort-1", "effort", None),
        ]
    assert requests[0] == requests[1]


def launched_held(host, job_id: str) -> HeldTrainSubject:
    """The held Train checkpoints an Evaluate was admitted with."""
    return HeldTrainSubject.model_validate(
        host.jobs(job_id=job_id, include_launch=True)[0]["launch"]["payload"]["canonical_request"]["held"],
    )


def test_saved_series_settles_late_partial_and_all_gap_results(inline_host, trained, tmp_path, monkeypatch):
    store_path, first, producer, finished = trained
    registry = new_application_registry_bundle()
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = "series"
    jobs = JobService(inline_host, registry)
    train = next(run for run in first.plan.runs if run.kind == "train")
    assert "demanded" not in inline_host.jobs(job_id=producer.job_id, include_launch=True)[0]["launch"]["payload"]

    raw = _ruled([{"at": 4}, {"at": 1}, {"at": 2}, {"at": 3}])
    raw["steps"]["empty"] = deepcopy(raw["steps"]["baseline"])
    raw["steps"]["empty"]["inputs"]["subject"]["checkpoint"] = [{"at": 2}, {"at": 4}]
    _save_reader(folders, project, raw, store_path)
    plan = folders.read_plan(project, revision=None)
    assert not plan.plan.diagnostics
    rows = {run.key.step: run for run in plan.plan.runs}
    assert rows["train"].request_id == train.request_id
    assert next(run for run in first.plan.runs if run.kind == "evaluate").request_id != rows["baseline"].request_id

    run_keys = (rows["baseline"].key, rows["empty"].key)
    submission = jobs.admit_plan(folders, plan, run_keys=run_keys, token=token("evaluation"))
    for item, expected, observed in zip(submission.items, ([1, 2, 3, 4], [2, 4]), ([1, 3], []), strict=True):
        assert item.disposition == "admitted"
        row = ended(inline_host, item.job_id)
        assert row["state"] == "succeeded", row["outcome"]
        held = launched_held(inline_host, item.job_id)
        assert [source.pointer.completed_updates for source in held.checkpoints] == observed
        gaps = [{"update": update, "reason": "checkpoint_unavailable"} for update in expected if update not in observed]
        assert held.closure.kind == "completion"
        assert held.closure.receipt.sha256 == finished["outcome"]["completion"]["receipt"]["manifest_sha256"]
        result = jobs.read_evaluation_result(store=plan.store_path, job_id=item.job_id)
        manifest = result._manifest()
        assert manifest.provenance.metadata["checkpoint_selection"]["gaps"] == gaps
        assert manifest.metadata["placement"] == "ordinary"
        store = ImmutableArtifactBlobProvider(plan.store_path)
        success = SuccessView(store).read_attempt(item.job_id)
        assert success.ref.model_dump(mode="json") == row["answer"]["receipt"]
        bound, = success.receipt.inputs["subject"]
        value = EvaluationSubjectValue.model_validate(bound.descriptor)
        assert value.requested == tuple(expected)
        assert [gap.model_dump(mode="json") for gap in value.gaps] == gaps
        tree = store.get_tree(success_content_ref(bound.content))
        if observed:
            assert [member.coordinate for member in value.resolved.members] == observed
            models = {file.relative_path.split("/")[1] for file in tree.files if file.relative_path.startswith("models/")}
            assert len(models) == len(observed)
        else:
            assert value.resolved is None and bound.evaluation_subject.checkpoints == ()
            assert [file.relative_path for file in tree.files] == ["binding.json"]
        assert bound.evaluation_subject.closure.receipt.sha256 == finished["outcome"]["completion"]["receipt"]["manifest_sha256"]
        shallow = StoreClosureRef(roots=(ReceiptRoot(receipt=success.ref),))
        destination = ImmutableArtifactBlobProvider(tmp_path / f"shallow-{item.job_id}")
        sync_store(store, destination, shallow, destination_ref="proof/evaluate")
        assert bound.evaluation_subject.closure.checkpoint.transaction in ReceiptClosure(destination).walk(shallow)
        assert [parent.id for parent in manifest.input_training_runs] == [finished["outcome"]["completion"]["receipt"]["manifest_id"]]
        with result.open() as dataset:
            assert dataset.data("update").tolist() == observed
            if not observed:
                assert dataset.descriptor.variables == {}
    restart(inline_host)
    assert jobs.admit_plan(folders, plan, run_keys=run_keys, token=token("evaluation")) == submission
    for item in submission.items:
        jobs.read_evaluation_result(store=plan.store_path, job_id=item.job_id)
    service = ProjectPlanService(folders, jobs)
    view = service.read(project, revision=plan.revision)
    projected = service.response(view, include_window_map=True)
    results = {row.key.step: row for row in projected.window_map.evaluations}
    curves = {}
    for step, expected, observed in (("baseline", [1, 2, 3, 4], [1, 3]), ("empty", [2, 4], [])):
        evaluation = results[step]
        detail = view.evaluations.detail(RunKey(evaluation.key.variant, step, evaluation.key.row)).result
        assert evaluation.checkpoint_series.requested == expected
        assert evaluation.checkpoint_series.subject.step == "train"
        assert detail.placement == "ordinary"
        assert [source.completed_updates for source in detail.checkpoint_sources or []] == observed
        assert [gap.model_dump() for gap in detail.checkpoint_gaps] == [
            {"update": update, "reason": "checkpoint_unavailable"} for update in expected if update not in observed
        ]
        read = StudioSavedEvaluationRead(revision=plan.revision, key=evaluation.key, job_id=evaluation.result.job_id)
        with monkeypatch.context() as probe:
            def unexpected_tensor(*args):
                pytest.fail("Held-out Results authenticated an entire tensor on read")

            probe.setattr(ArrayContainerReader, "read_tensor", unexpected_tensor)
            curve = service.evaluation_objective(project, read)
        curves[step] = curve
        assert curve.requested == expected
        assert curve.receipt == evaluation.result.receipt
        assert curve.lineage == [producer.job_id]
        assert curve.gaps == detail.checkpoint_gaps
        assert detail.trials == len(curve.trials)
        assert [point.checkpoint.completed_updates for point in curve.points] == observed
        with jobs.read_evaluation_result(store=plan.store_path, job_id=read.job_id).open() as dataset:
            if observed:
                assert curve.condition == dataset.data("condition").item()
                assert curve.trials == dataset.data("trial").tolist()
                assert [point.total for point in curve.points] == dataset.data("objective/total")[:, 0].tolist()
                terms = [point.terms[0] for point in curve.points]
                assert [term.value for term in terms] == dataset.data("objective/terms/effort")[:, 0].tolist()
                assert [term.coverage for term in terms] == dataset.data("objective/coverage/effort")[:, 0].tolist()
            else:
                assert curve.condition is None and not curve.points
                assert curve.trials == []
                assert "trial" not in dataset.descriptor.dimensions
        wrong_row = results["empty" if step == "baseline" else "baseline"].key
        with pytest.raises(Refused) as missing:
            service.evaluation_objective(project, read.model_copy(update={"key": wrong_row}))
        assert isinstance(missing.value.refusals[0], JobMissing)

    raw["steps"]["empty"]["base"]["inline"]["params"]["seed"] += 1
    _save_reader(folders, project, raw, store_path)
    new_plan = folders.read_plan(project, revision=None)
    stale = next(row for row in service.read(project, revision=new_plan.revision).evaluations.values()
                 if row.key.step == "empty")
    assert stale.status == "stale" and stale.previous.revision == plan.revision
    assert service.evaluation_objective(project, StudioSavedEvaluationRead(
        revision=new_plan.revision, key=stale.key, job_id=stale.previous.job_id,
    )) == curves["empty"]
    empty = next(run for run in new_plan.plan.runs if run.key.step == "empty")
    closure_manifest = canonical_manifest_path(
        "TrainingRunManifest", finished["outcome"]["completion"]["receipt"]["manifest_id"], root=store_path,
    )
    original = closure_manifest.read_bytes()
    try:
        closure_manifest.write_bytes(original + b" ")
        (corrupt,) = jobs.admit_plan(folders, new_plan, run_keys=(empty.key,), token=token("corrupt-closure")).items
        # A run manifest that differs from the digest its job receipt recorded is unreadable, refused at admission.
        assert corrupt.disposition == "rejected" and "receipt cannot be read" in corrupt.reason
    finally:
        closure_manifest.write_bytes(original)


def test_a_train_publishes_each_saved_update_before_it_reports_passing_it(inline_host, tmp_path, monkeypatch):
    """Caught: a Train, or its Resume, reports progress past an update it saves before it publishes that update, so a
    waiting Evaluate shows it waits for an update the Train has passed (`feedbax.host.store._pending_checkpoint`
    reads the publications alone)."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(progress, "INTERVAL", 0.0)
    reported: list[tuple[str, int]] = []
    ingest = Store.ingest

    def read(store, row, kind, data):
        """Record what the Host reads of the worker's event log, in the order the worker wrote it."""
        if sole_request(row).startswith("train:"):
            if kind == "progress":
                reported.append((kind, data["completed"]))
            elif kind == "publication":
                reported.append((kind, data["checkpoint_product"]["checkpoint"]["completed_updates"]))
        return ingest(store, row, kind, data)

    monkeypatch.setattr(Store, "ingest", read)
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    raw = definition([{"every": 2}])
    raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 6
    save_project(folders.root / "ordered", Project.model_validate(raw))
    plan = folders.read_plan("ordered", revision=None)
    (train,) = [run.key for run in plan.plan.runs if run.kind == "train"]

    def check(job: str, state: str, *, passing: int) -> None:
        row = ended(inline_host, job)
        assert ("progress", passing) in reported, reported
        published = set()
        for kind, update in reported:
            if kind == "publication":
                published.add(update)
            else:
                assert {saved for saved in (0, 2, 4, 6) if saved < update} <= published, reported
        assert row["state"] == state, row["outcome"]

    (first,) = jobs.admit_plan(folders, plan, run_keys=(train,), token=token("until"), until=3).items
    check(first.job_id, "stopped", passing=3)
    resumed = resume(jobs, plan, first.job_id, token("resume"), guards=no_guards)
    check(resumed.job_id, "succeeded", passing=6)


def test_completed_resume_settles_gaps_while_its_parent_remains_resumable(inline_host, tmp_path, monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    project = "resumed-series"
    save_project(folders.root / project, Project.model_validate(definition([{"at": 1}, {"at": 2}, {"at": 4}])))
    plan = folders.read_plan(project, revision=None)
    rows = {run.kind: run for run in plan.plan.runs}
    inline_host.policy(compute=1)
    install_inline_finite_gate(monkeypatch, tmp_path, stop_at=3, resume_at=4)
    service = ProjectPlanService(folders, jobs)

    def saved_evaluation():
        return service.read(project, revision=plan.revision).evaluations[rows["evaluate"].key]

    release = tmp_path / "release-compute"
    blocker = inline_job("occupy-compute", held_until_released(release))
    admit(inline_host, blocker.id, blocker)
    wait_until(lambda: job_row(inline_host, blocker.id, "running"))
    try:
        producer, evaluate = jobs.admit_plan(
            folders, plan, run_keys=(rows["train"].key, rows["evaluate"].key), token=token("series"),
        ).items
        assert producer.disposition == evaluate.disposition == "admitted"
        queued = saved_evaluation().checkpoint_attempt
        assert queued.job_id == evaluate.job_id
        assert queued.placement.model_dump(mode="json") == {"location": "ordinary", "reason": "unqualified"}
        assert queued.pending.producer_job_id == producer.job_id
        assert queued.pending.state == "queued" and queued.pending.next_update == 2
    finally:
        release.touch()
    wait_until(lambda: (tmp_path / "before-stop").exists())
    jobs.stop([producer.job_id], "checkpoint")
    wait_until(lambda: job_row(inline_host, producer.job_id, "stopped"))
    assert job_row(inline_host, evaluate.job_id, "queued") is not None

    evaluation = saved_evaluation()
    attempt = evaluation.checkpoint_attempt.model_dump(mode="json")
    assert evaluation.request_id == rows["evaluate"].request_id
    assert evaluation.checkpoint_series.requested == [1, 2, 4]
    assert attempt == {
        "job_id": evaluate.job_id,
        "placement": queued.placement.model_dump(mode="json"),
        "pending": {
            "producer_job_id": producer.job_id,
            "producer_request_id": rows["train"].request_id,
            "state": "resumable",
            "recovery_update": 3,
            "next_update": 4,
        },
    }
    restart(inline_host)
    assert saved_evaluation().checkpoint_attempt.model_dump(mode="json") == attempt
    resumed = resume(jobs, plan, producer.job_id, token("resume"), guards=no_guards)
    try:
        wait_until(lambda: (tmp_path / "resumed-interior").exists())
        # The worker has published update 4; the Host reports it once it has read that event.
        pending = wait_until(lambda: (
            pending if (pending := saved_evaluation().checkpoint_attempt.pending).next_update is None else None
        ))
        assert pending.producer_job_id == resumed.job_id
        assert pending.state == "running"
    finally:
        (tmp_path / "finish-train").touch()
    wait_until(lambda: job_row(inline_host, resumed.job_id, "succeeded"))
    result = wait_until(lambda: job_row(inline_host, evaluate.job_id, "succeeded"))
    held = result["edges"][0]["binding"]["held"]
    assert held["closure"]["kind"] == "completion"
    assert held["closure"]["checkpoint"]["pointer"]["run_id"] == resumed.job_id
    assert [checkpoint["pointer"]["completed_updates"] for checkpoint in held["checkpoints"]] == [2, 4]
    assert [checkpoint["pointer"]["run_id"] for checkpoint in held["checkpoints"]] == [producer.job_id, resumed.job_id]
    evaluation = saved_evaluation()
    assert evaluation.checkpoint_attempt.model_dump(mode="json") == {
        "job_id": evaluate.job_id, "placement": attempt["placement"],
    }
    curve = service.evaluation_objective(project, StudioSavedEvaluationRead(
        revision=plan.revision, key=evaluation.key, job_id=evaluate.job_id,
    ))
    assert curve.lineage == [producer.job_id, resumed.job_id]
    assert [point.checkpoint.transaction_root_sha256 for point in curve.points] == [
        checkpoint["pointer"]["transaction_root_sha256"] for checkpoint in held["checkpoints"]
    ]


# Catches a Train that saves updates its rule does not state, or misses its last.
def test_a_train_saves_exactly_the_updates_its_rule_states_and_its_last(inline_host, trained, tmp_path):
    store_path = trained[0]
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    _save_reader(folders, "rule", _ruled([{"every": 1}]), store_path)
    plan = folders.read_plan("rule", revision=None)
    assert not plan.plan.diagnostics
    rows = {run.key.step: run for run in plan.plan.runs}
    (item,) = jobs.admit_plan(folders, plan, run_keys=(rows["baseline"].key,), token=token("read")).items
    row = wait_until(lambda: row if (row := job_row(inline_host, item.job_id))["outcome"] is not None else None)
    assert row["state"] == "succeeded", row["outcome"]
    held = launched_held(inline_host, item.job_id)
    assert [source.pointer.completed_updates for source in held.checkpoints] == [1, 3, 5, 7]
    assert held.closure.kind == "completion"
    with jobs.read_evaluation_result(store=plan.store_path, job_id=item.job_id).open() as dataset:
        assert dataset.data("update").tolist() == [update for update in _SAVED if update]


# Catches a cadence counted from a continuation's start instead of the absolute update clock, and a step without a
# rule that stops saving every 100 updates.
def test_plan_states_the_updates_each_train_saves_on_the_absolute_clock():
    from feedbax.planner.project_plan import compile_project

    raw = definition([{"every": 2}])
    del raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"]
    raw["steps"]["train"]["base"]["inline"]["training_config"]["n_batches"] = 250
    raw["steps"]["successor"] = {
        "label": "Successor", "kind": "train", "base": {"step": "train"},
        "inputs": {"checkpoint": {"step": "train", "checkpoint": "last"}},
        "deltas": [{"layer_id": "continue", "patches": [
            {"path": "checkpoint_initialization", "op": "add", "value": {
                "mode": "continue_from", "source_completed_updates": 250,
                "state": "preserve", "schedule": "continue", "rng": "carry",
            }},
            {"path": "training_config.n_batches", "op": "replace", "value": 270},
        ]}],
    }
    plan = compile_project(Project.model_validate(raw), application_registries())
    saved = {row.key.step: row.train.saved_updates for row in plan.rows if row.train is not None}
    assert saved == {"train": (0, 100, 200, 250), "successor": (300, 400, 500, 520)}


# Catches a Train that does not save the state it starts from, an update-0 read that returns trained weights, runs
# whose starting weights depend on their method settings, and a Train initialised from a checkpoint that starts from
# freshly built weights instead.
def test_each_train_saves_its_starting_state_as_update_zero(inline_host, tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    raw = definition([{"at": 0}, {"at": 4}])
    train = raw["steps"]["train"]
    del train["base"]["inline"]["training_config"]["checkpoints"]
    train["base"]["inline"]["settings"]["optimizer"]["learning_rate"]["value"] = 0.05
    train["sweep"] = {"axes": {"rate": {"values": {"base": {}, "fast": {"patches": {
        "settings.optimizer.learning_rate.value": {"value": 0.2},
    }}}}}}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    successor = deepcopy(train)
    del successor["sweep"]
    successor["label"] = "Successor"
    successor["base"]["inline"]["checkpoint_initialization"] = "initialize_from"
    successor["inputs"] = {"checkpoint": {"step": "train", "where": {"rule": "rate=base"}, "checkpoint": "last"}}
    raw["steps"]["successor"] = successor
    raw["steps"]["started"] = deepcopy(raw["steps"]["baseline"])
    del raw["steps"]["started"]["sweep"]
    raw["steps"]["started"]["inputs"]["subject"] = {"step": "successor", "checkpoint": [{"at": 0}]}
    save_project(folders.root / "origin", Project.model_validate(raw))
    plan = folders.read_plan("origin", revision=None)
    assert not plan.plan.diagnostics, plan.plan.diagnostics
    trains = tuple(run.key for run in plan.plan.runs if run.kind == "train")
    for item in jobs.admit_plan(folders, plan, run_keys=trains, token=token("train")).items:
        wait_until(partial(job_row, inline_host, item.job_id, "succeeded"))
    evaluations = {run.key: run for run in plan.plan.runs if run.kind == "evaluate"}
    states = {}
    for item, key in zip(
        jobs.admit_plan(folders, plan, run_keys=tuple(evaluations), token=token("read")).items, evaluations, strict=True,
    ):
        row = ended(inline_host, item.job_id)
        assert row["state"] == "succeeded", row["outcome"]
        producer = evaluations[key].inputs["subject"].producer
        result = jobs.read_evaluation_result(store=plan.store_path, job_id=item.job_id)
        position = next(name for name in result.outputs if name.endswith("effector~1position"))
        with result.open([position]) as dataset:
            hand = np.asarray(dataset.data(position))
            states[producer.step, producer.row] = dataset.data("update").tolist(), hand
    assert states.keys() == {("train", "rate=base"), ("train", "rate=fast"), ("successor", "default")}
    (base_updates, base), (fast_updates, fast) = states["train", "rate=base"], states["train", "rate=fast"]
    assert base_updates == fast_updates == [0, 4]
    assert not np.allclose(base[0], base[1])
    assert np.allclose(base[0], fast[0]) and not np.allclose(base[1], fast[1])
    started_updates, started = states["successor", "default"]
    assert started_updates == [0]
    assert np.allclose(started[0], base[1]) and not np.allclose(started[0], base[0])
