"""Accepted saved Evaluate terminal evidence commits once through Host replay."""

import json
import os
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

from feedbax.contracts.jobs import ReplayTrial
from feedbax.contracts.artifact_custody import ArtifactBlobIntegrityError, ContentObjectRef
from feedbax.contracts.effective_success import success_content_ref
from feedbax.contracts.model_checkpoint import model_replica_array_path
from feedbax.contracts.project import Project
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.contracts.store_check import CheckResult
from feedbax.cli import main as cli_main
from feedbax.host import HostError
from feedbax.jobs import JobService
from feedbax.persistence.array_container import ArrayContainerError, ArrayContainerReader
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.content_retention import _read_index
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.persistence.store_sync import sync_store
from feedbax.persistence.canonical_evaluate import evaluation_manifest_id, states_ref
from feedbax.web.services.project_folder import ProjectFolderService
from tests.support.application_registry import application_registries, new_application_registry_bundle
from tests.support.trial_replay import trial_rows
from tests.support.saved_project import save_project
from tests.support.host import admit, held_until_released, job_row, restart, run_job, token, wait_until, run_rows
from tests.support.saved_update_series import definition
from tests.support.store_damage import writable_store_object

PROJECT = "evaluate-store"


def _definition():
    """`definition` whose Train saves only its start and its last update, which the Evaluate reads."""
    raw = definition("last")
    del raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"]
    return raw


def _trained(inline_host, tmp_path, monkeypatch):
    """A saved project whose Train has succeeded on `host`."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jobs = JobService(inline_host, new_application_registry_bundle())
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    save_project(folders.root / PROJECT, Project.model_validate(_definition()))
    plan = folders.read_plan(PROJECT, revision=None)
    runs = {run.kind: run for run in plan.plan.runs}
    (train,) = run_rows(jobs, folders, plan, (runs["train"].key,))
    return jobs, folders, plan, runs, train


@pytest.mark.real_process(
    "The Host dies inside the terminal Store commit of a real Evaluate, and the next Host "
    "republishes it over the committed receipt, or fails it when the committed evidence is "
    "damaged."
)
@pytest.mark.parametrize("damage", [False, True], ids=["replay", "damaged"])
def test_accepted_saved_evaluate_recovers_committed_store_attempt(private_host, tmp_path, monkeypatch, damage):
    inline_host = private_host
    jobs, folders, plan, runs, train = _trained(inline_host, tmp_path, monkeypatch)
    project = PROJECT
    inline_host.policy(compute=1)
    release = tmp_path / "release"
    gate = run_job(
        "gate",
        held_until_released(release),
        project=project,
    )
    admit(inline_host, token("gate"), gate)
    wait_until(lambda: job_row(inline_host, gate.id, "running"))

    def submit(name):
        return jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token(name), again=(runs["evaluate"].key,))

    first = submit("prior")
    release.touch()
    prior = wait_until(lambda: job_row(inline_host, first.items[0].job_id, "succeeded"))
    release.unlink()
    gate = run_job("retry-gate", gate.launch.argv[2], project=project)
    admit(inline_host, token("retry-gate"), gate)
    wait_until(lambda: job_row(inline_host, gate.id, "running"))
    store = ImmutableArtifactBlobProvider(plan.store_path)
    from feedbax.contracts.effective_success import INDEX_REF

    previous_index = store.read_ref(INDEX_REF)
    (stopped,) = submit("stop-before-publication").items
    assert jobs.stop((stopped.job_id,), "checkpoint")[0].job.status == "stopped"
    assert store.read_ref(INDEX_REF) == previous_index
    submission = submit("evaluate")
    (evaluate,) = submission.items
    assert evaluate.disposition == "admitted"
    attempt = evaluate.job_id
    probe = tmp_path / "probe"
    probe.mkdir()
    marker = probe / "committed"
    (probe / "sitecustomize.py").write_text(dedent(f"""\
        import errno
        import os
        from pathlib import Path

        from feedbax.host.store import Store
        import feedbax.host.evaluate_success as publisher

        finished = Store.finished
        publish = publisher.publish_evaluate_success
        marker = Path({str(marker)!r})
        pending = marker.with_suffix(".pending")

        def publish_once(**kwargs):
            if kwargs["attempt"] == {attempt!r} and not pending.exists():
                pending.touch()
                raise OSError(errno.EIO, "injected transient Store failure")
            return publish(**kwargs)

        def interrupt(self, row, outcome):
            if row["id"] == {attempt!r} and "store_success" in outcome and not marker.exists():
                marker.write_text(outcome["store_success"][0])
                os._exit(81)
            return finished(self, row, outcome)

        publisher.publish_evaluate_success = publish_once
        Store.finished = interrupt
    """))
    with monkeypatch.context() as env:
        env.setenv("PYTHONPATH", os.pathsep.join((str(probe), str(Path.cwd()), os.environ.get("PYTHONPATH", ""))))
        restart(inline_host)
        release.touch()
        wait_until(marker.exists)
        view = SuccessView(store)
        committed = view.read_attempt(attempt)
        assert committed.ref.sha256 == marker.read_text()
        assert committed.receipt.supersedes.model_dump(mode="json") == prior["outcome"]["store_success"]
        if damage:
            # Equal Evaluate results share dataset bytes. Damage unique attempt evidence instead.
            target = store.object_path(committed.receipt.evaluation_manifest)
            target.unlink()

        def recovered():
            try:
                return job_row(inline_host, attempt, "failed" if damage else "succeeded")
            except HostError as error:
                if error.code != "disconnected":
                    raise
                return None

        result = wait_until(recovered)
    assert result["delivery"] == 1
    assert submit("evaluate") == submission
    assert marker.with_suffix(".pending").exists()
    assert SuccessView(store).attempt_ref(attempt) == committed.ref
    if not damage:
        assert ContentObjectRef.model_validate(result["outcome"]["store_success"]) == committed.ref
        assert SuccessView(store).authored(runs["evaluate"].request_id) == committed
        return
    assert result["outcome"]["error"]["code"] == "publication_failed"
    assert "store_success" not in result["outcome"]
    prior_result = jobs.read_evaluation_result(store=plan.store_path, job_id=prior["id"])
    with prior_result.open_states() as dataset:
        assert dataset.data("checkpoint").tolist() == [4]


def test_committed_evaluate_damage_is_found_by_check_and_recomputed(inline_host, tmp_path, monkeypatch, capsys):
    from feedbax.contracts.effective_success import INDEX_REF

    jobs, folders, plan, runs, train = _trained(inline_host, tmp_path, monkeypatch)
    project = PROJECT
    store = ImmutableArtifactBlobProvider(plan.store_path)

    def submit(name):
        return jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token(name), again=(runs["evaluate"].key,))

    (first,) = submit("prior").items
    prior = wait_until(lambda: job_row(inline_host, first.job_id, "succeeded"))
    (evaluate,) = submit("evaluate").items
    attempt = evaluate.job_id
    result = wait_until(lambda: job_row(inline_host, attempt, "succeeded"))
    committed = SuccessView(store).read_attempt(attempt)
    assert committed.receipt.supersedes.model_dump(mode="json") == prior["outcome"]["store_success"]
    attempt_roots = {evaluation_manifest_id(first.job_id), evaluation_manifest_id(attempt)}
    assert {root.root_id for root in _read_index(store).roots if root.root_id in attempt_roots and root.released} == attempt_roots
    subject = committed.receipt.inputs["subject"][0].evaluation_subject
    assert subject.terminal_checkpoint.run_id == train["id"]
    original = jobs.read_evaluation_result(store=plan.store_path, job_id=attempt)
    (states,) = committed.receipt.products["states"]
    assert states.content.sha256 == original._manifest().artifacts[0].sha256
    manifest = original._manifest()
    states_binding = states_ref(manifest)
    train_success = SuccessView(store).read_attempt(train["id"])
    assert train_success is not None and train_success.receipt.continuation is not None
    assert subject.terminal_receipt == train_success.ref
    assert subject.terminal_checkpoint == train_success.receipt.continuation.provenance
    train_slot = train_success.receipt.continuation.state.extra.object
    train_path = store.object_path(train_slot)
    train_raw = train_path.read_bytes()
    project_root = folders.root / project
    check = ["check", str(project_root), "--json"]
    before = store.read_ref(INDEX_REF)

    def checked(args, status):
        capsys.readouterr()
        assert cli_main([*check, *args]) == status
        output = capsys.readouterr()
        report = CheckResult.model_validate_json(output.out)
        return report, [json.loads(line) for line in output.err.splitlines()]

    # Every selection is checked again below, where its exact findings rule out one on intact evidence.
    report, diagnostics = checked(["--store"], 0)
    assert report.scope.verified_objects and report.scope.verified_bytes
    assert report.findings == () and diagnostics == []
    producer_request = store.object_path(train_success.receipt.request.object)
    parked_request = producer_request.with_suffix(".held")
    producer_request.rename(parked_request)
    try:
        report, diagnostics = checked(["--attempt", attempt], 1)
        assert report.findings[0].address == train_success.receipt.request.object.object_id
        assert report.findings[0].path == str(producer_request) and diagnostics == []
        assert any(finding.code == "check_incomplete" for finding in report.findings)
    finally:
        parked_request.rename(producer_request)
    from feedbax.contracts.effective_success import TerminalTrainSubject
    from feedbax.persistence.evaluation_subject import read_terminal_train_subject
    from feedbax.persistence.receipt_content import success_content_objects

    (model,) = train_success.receipt.products["checkpoint"]
    members = success_content_objects(store, model)
    model_tree = store.get_tree(success_content_ref(model.content))
    model_array = next(file.object for file in model_tree.files if file.relative_path == model_replica_array_path(0))
    assert model_array in members
    model_path = store.object_path(model_array)
    model_raw = model_path.read_bytes()
    with writable_store_object(model_path):
        model_path.write_bytes(model_raw[:-1] + bytes([model_raw[-1] ^ 1]))
    try:
        checked(["--attempt", train["id"]], 1)
        binding = next(edge["binding"] for edge in result["edges"] if edge["authenticated_completion"])
        pin = TerminalTrainSubject.model_validate(binding["terminal"])
        with pytest.raises(ArtifactBlobIntegrityError, match=model_array.sha256):
            read_terminal_train_subject(store, pin, runs["train"].request_id)
        new_definition = _definition()
        new_definition["steps"]["baseline"]["base"]["inline"]["params"]["seed"] += 1
        save_project(folders.root / project, Project.model_validate(new_definition))
        new_plan = folders.read_plan(project, revision=None)
        new_evaluate = next(run for run in new_plan.plan.runs if run.kind == "evaluate")
        (new_reader,) = jobs.admit_plan(folders, new_plan, run_keys=(new_evaluate.key,), token=token("blocked")).items
        assert new_reader.disposition == "admitted"
        blocked = wait_until(lambda: job_row(inline_host, new_reader.job_id, "blocked"))
        assert blocked["delivery"] == 0 and model_array.sha256 in blocked["outcome"]["error"]["message"]
        requests = {runs["train"].request_id, runs["evaluate"].request_id}
        attempts = jobs.read_plan_attempts(project=plan.project_id, store=plan.store_path, requests=requests)
        assert any(row.job_id == attempt and row.status == "succeeded"
                   for row in attempts.by_request[runs["evaluate"].request_id])
    finally:
        assert store.store_object(model_raw) == model_array
        save_project(folders.root / project, Project.model_validate(_definition()))
    with writable_store_object(train_path):
        damaged_train = train_raw[:-1] + bytes([train_raw[-1] ^ 1])
        try:
            train_path.write_bytes(damaged_train)
            report, diagnostics = checked(["--attempt", train["id"]], 1)
            assert [entry.address for entry in report.findings] == [train_slot.object_id]
            assert [entry.path for entry in report.findings] == [str(train_path)] and diagnostics == []
            assert train_path.read_bytes() == damaged_train
            assert store.read_ref(INDEX_REF) == before
            requests = {runs["train"].request_id, runs["evaluate"].request_id}
            attempts = jobs.read_plan_attempts(project=plan.project_id, store=plan.store_path, requests=requests)
            (train_result,) = attempts.by_request[runs["train"].request_id]
            assert train_result.status == "corrupt" and train_slot.sha256 in train_result.reason
            assert all(row.status == "succeeded" for row in attempts.by_request[runs["evaluate"].request_id]
                       if row.job_id in {attempt, prior["id"]})
        finally:
            train_path.write_bytes(train_raw)
    with original.open_states(verify=True) as dataset:
        position = dataset.descriptor.attrs["trial_record"]["positions"][0]
        trial = dataset.data("trial")[1]
        expected = dataset.data(position, (0, 0, 1))
        expected_axis = dataset.data("state_time").tolist()

    read_slice = ArrayContainerReader.read_unverified_slice
    reads = []

    def observe_slice(reader, name, index):
        reads.append((name, index))
        return read_slice(reader, name, index)

    def unexpected_tensor(*args):
        pytest.fail("The default Store-owned reader verified a whole tensor")

    with monkeypatch.context() as probe:
        probe.setattr(ArrayContainerReader, "read_unverified_slice", observe_slice)
        probe.setattr(ArrayContainerReader, "read_tensor", unexpected_tensor)
        with original.open_states() as dataset:
            assert not reads
            np.testing.assert_array_equal(dataset.data(position, (0, 0, 1)), expected)
            assert reads == [(position, (0, 0, 1))]
        reads.clear()
        replayed = original.replay(ReplayTrial(kind="trial", id=trial))
        assert ("checkpoint", ()) in reads and ("state_time", ()) in reads
        assert (position, (0, 0, 1)) in reads
        assert all(index == (0, 0, 1) for name, index in reads if name not in {"checkpoint", "state_time"})
        assert replayed.state_time == expected_axis
        assert trial_rows(replayed.drawn)[0]["states"][replayed.position]["samples"] == expected.tolist()

    path = store.object_path(states_binding.object_ref)
    raw = path.read_bytes()
    header_end = 8 + int.from_bytes(raw[:8], "little")
    offsets = json.loads(raw[8:header_end])[position]["data_offsets"]
    offset = header_end + offsets[0] + expected.nbytes
    altered = raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset + 1:]
    closure = StoreClosureRef(roots=(ReceiptRoot(receipt=committed.ref),), include_ancestry=True)
    destination = ImmutableArtifactBlobProvider(tmp_path / "copied")
    mode = path.stat().st_mode & 0o777
    path.chmod(mode | 0o200)
    try:
        with pytest.raises(ArtifactBlobIntegrityError, match="changed during read"):
            with original.open_states() as dataset:
                np.testing.assert_array_equal(dataset.data(position, (0, 0, 1)), expected)
                path.write_bytes(altered)
        with original.open_states() as dataset:
            assert dataset.data(position, (0, 0, 1)).tobytes() != expected.tobytes()
        with pytest.raises(ArrayContainerError, match="digest mismatch"):
            with original.open_states(verify=True) as dataset:
                dataset.data(position, (0, 0, 1))
        with pytest.raises(ArtifactBlobIntegrityError):
            store.verify_object(states_binding.object_ref)
        for selection in (["--store"], ["--attempt", attempt], ["--attempt", prior["id"]], []):
            report, diagnostics = checked(selection, 1)
            assert [entry.address for entry in report.findings] == [states_binding.object_ref.object_id]
            assert [entry.path for entry in report.findings] == [str(path)] and diagnostics == []
        assert path.read_bytes() == altered and store.read_ref(INDEX_REF) == before
        from feedbax.jobs import JobConflict
        from feedbax.persistence.store_damage import read_damage

        reopened = ImmutableArtifactBlobProvider(plan.store_path)
        assert read_damage(reopened, states.content.sha256) is not None
        requests = {runs["train"].request_id, runs["evaluate"].request_id}
        attempts = jobs.read_plan_attempts(project=plan.project_id, store=plan.store_path, requests=requests)
        saved = next(row for row in attempts.by_request[runs["evaluate"].request_id] if row.job_id == attempt)
        assert saved.status == "corrupt" and states.content.sha256 in saved.reason
        with pytest.raises(JobConflict, match=states.content.sha256):
            jobs.read_evaluation_result(store=plan.store_path, job_id=attempt)
        with pytest.raises(ArtifactBlobIntegrityError):
            sync_store(store, destination, closure, destination_ref="proof/evaluate-closure")
        assert destination.read_ref("proof/evaluate-closure") is None
    finally:
        path.write_bytes(raw)
        path.chmod(mode)
    # A read of restored bytes does not clear an outstanding observation.
    with pytest.raises(ArtifactBlobIntegrityError, match=states.content.sha256):
        with original.open_states():
            pytest.fail("known damaged result was opened")
    (recomputed,) = submit("recompute-damaged").items
    assert recomputed.disposition == "admitted" and recomputed.job_id != attempt
    verified = wait_until(lambda: job_row(inline_host, recomputed.job_id, "succeeded"))
    latest = SuccessView(store).read_receipt(ContentObjectRef.model_validate(verified["outcome"]["store_success"]))
    assert latest.supersedes == committed.ref and latest.products == committed.receipt.products
    assert read_damage(store, states.content.sha256) is None
    checked(["--attempt", attempt], 0)
    sync_store(store, destination, closure, destination_ref="proof/evaluate-closure")
    refs = ReceiptClosure(destination).walk(closure)
    assert committed.receipt.evaluation_manifest in refs
    assert committed.receipt.inputs["subject"][0].evaluation_subject.producer.object in refs
    from feedbax.contracts.dataset import DatasetProductRef
    from feedbax.persistence.dataset import open_stored_dataset

    with open_stored_dataset(destination, DatasetProductRef(
        content=states.content, descriptor_sha256=states.descriptor["descriptor_sha256"],
    )) as copied:
        assert copied.data("checkpoint").tolist() == [4]


def test_a_store_check_derives_each_receipt_once_however_many_roots_reach_it(inline_host, tmp_path, monkeypatch, capsys):
    from collections import Counter

    from feedbax.persistence import array_container, artifact_custody, receipt_closure, store_check
    from feedbax.persistence.store_check import check_store

    jobs, folders, plan, runs, _ = _trained(inline_host, tmp_path, monkeypatch)
    (evaluate,) = jobs.admit_plan(folders, plan, run_keys=(runs["evaluate"].key,), token=token("evaluate")).items
    wait_until(lambda: job_row(inline_host, evaluate.job_id, "succeeded"))
    store = ImmutableArtifactBlobProvider(plan.store_path)
    receipt = SuccessView(store).read_attempt(evaluate.job_id).ref
    hold = StoreClosureRef(roots=(ReceiptRoot(receipt=receipt),), include_ancestry=True).model_dump(mode="json")
    for name in ("holds/first", "holds/second"):
        assert store.compare_and_swap_ref(name, expected=None, replacement=hold)
    derived = Counter()
    for name in ("verify_evaluation_success_evidence", "evaluation_subject_objects"):
        def counted(*args, _derive=getattr(receipt_closure, name), _name=name, **kwargs):
            derived[_name] += 1
            return _derive(*args, **kwargs)
        monkeypatch.setattr(receipt_closure, name, counted)

    hashed = Counter()
    containers = Counter()

    def counted_open(target, *args, _open=store_check._open_blob_for_read, **kwargs):
        hashed[target.name] += 1
        return _open(target, *args, **kwargs)

    def counted_tensors(chunks, *, expected_descriptor_sha256, _verify=store_check.verify_container_chunks):
        containers[expected_descriptor_sha256] += 1
        return _verify(chunks, expected_descriptor_sha256=expected_descriptor_sha256)

    def decoded(*args, **kwargs):
        pytest.fail("A Store check read a tensor through safetensors")

    monkeypatch.setattr(store_check, "_open_blob_for_read", counted_open)
    monkeypatch.setattr(store_check, "verify_container_chunks", counted_tensors)
    monkeypatch.setattr(array_container, "safe_open", decoded)

    result = check_store(store)

    assert result.findings == ()
    assert derived == {"verify_evaluation_success_evidence": 1, "evaluation_subject_objects": 1}
    stored = {path.name for path in (store.root / "artifacts" / "sha256").glob("??/*") if path.is_file()}
    assert hashed == Counter(stored) and result.scope.verified_objects == len(stored)
    assert containers and set(containers.values()) == {1}

    opened = []

    def watched_open(target, *args, _open=artifact_custody._open_blob_for_read, **kwargs):
        opened.append(target)
        return _open(target, *args, **kwargs)

    monkeypatch.setattr(artifact_custody, "_open_blob_for_read", watched_open)
    project_root = folders.root / PROJECT
    assert cli_main(["check", str(project_root), "--json"]) == 0
    assert CheckResult.model_validate_json(capsys.readouterr().out).findings == ()
    assert not [target for target in opened if (store.root / "artifacts") in target.parents]
