"""Rank each known group independently in saved Evaluate."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

from feedbax.contracts.project import Project
from feedbax.planner.project_plan import ElementChange, PlanRequests, RunKey, compile_project, diff_plan_requests
from feedbax.planner.plan_requests import dump_plan_requests, load_plan_requests
from feedbax.contracts.project_sources import ValueSource
from feedbax.contracts.request_identity import decode_request, encode_request
from feedbax.contracts.request_refs import BestRank, ProductRef
from feedbax.contracts.studio_project import StudioProjectPatchBatch
from feedbax.contracts.studio_subset import StudioSubsetToRowsRequest
from feedbax.persistence.train_metrics import final_metric_score
from feedbax.jobs import JobService, plan_attempt_key
from feedbax.persistence.artifact_custody import ImmutableArtifactBlobProvider
from feedbax.persistence.effective_success import SuccessView
from feedbax.persistence.evaluation_subject import evaluation_subject_objects
from feedbax.persistence.receipt_closure import ReceiptClosure
from feedbax.contracts.store_closure import ReceiptRoot, StoreClosureRef
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.project_location import ProjectFolderInvalid
from feedbax.web.services.project_plan import ProjectPlanService
from tests.support.saved_project import save_project
from tests.support.commands import command
from tests.support.host import ended, admit, held_until_released, job_row, restart, inline_job, token, wait_until
from tests.support.saved_best_evaluate import authored_best
from tests.support.application_registry import application_registries, new_application_registry_bundle


def grouped_project():
    raw = authored_best()
    train = raw["steps"]["train"]
    train["base"]["inline"]["seed"] = 0
    axes = train["sweep"]["axes"]
    del axes["rate"]["values"]["b"]
    axes["seed"] = {"values": {
        name: {"value": seed, "patches": {"seed": {"value": seed}}}
        for name, seed in (("one", 1), ("two", 2))
    }}
    raw["steps"]["baseline"]["inputs"]["subject"]["where"]["rule"] = "lowest 2 train_loss per seed"
    return raw


def evaluation_ranks(plan):
    return {
        run.inputs["subject"].member.key: run for run in plan.runs if run.kind == "evaluate"
    }


def _rank_review(state, root, target, plan):
    code, _, err = command(state, "plan", root, "--out", target)
    assert code == 0, err
    data = target.read_bytes()
    review, variants = load_plan_requests(data, application_registries())
    expected = PlanRequests.from_plan(plan)
    assert replace(review, source_index=None) == expected
    assert tuple(review.entries) == tuple(expected.entries)
    assert dump_plan_requests(review, variants) == data
    return review


def test_grouped_rank_plan_preserves_group_keys_and_diagnoses_invalid_groups():
    raw = grouped_project()
    plan = compile_project(Project.model_validate(raw), application_registries())
    assert not plan.diagnostics, plan.diagnostics
    ranks = evaluation_ranks(plan)
    subset = plan.subsets["default", "baseline", "subject"]
    assert [dict(group.coordinates) for group in subset.rank_groups] == [{"seed": "one"}, {"seed": "two"}]
    assert tuple(ranks) == subset.ranks
    assert len(ranks) == 4
    for group in subset.rank_groups:
        for position, key in enumerate(group.ranks, start=1):
            run = ranks[key]
            assert {axis: coordinate.value_id for axis, coordinate in run.coordinates.items()} == group.coordinates
            request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
            rank = request.inputs["subject"][0].reference
            assert isinstance(rank, BestRank) and rank.rank == position
            assert encode_request(request.spec, request.inputs).data == plan.requests[run.request_id]
            producers = run.inputs["subject"].candidates
            assert len(rank.candidates) == 2
            assert {producer.row.split("seed=")[1] for producer in producers} == {group.coordinates["seed"]}
            assert [item.request_id for item in rank.candidates] == [plan.row(producer).request_id for producer in producers]
    named = deepcopy(raw)
    subject = named["steps"]["baseline"]["inputs"]["subject"]
    named["documents"]["ranked"] = {"label": "Ranked", "schema": "subset", "payload": subject["where"]}
    subject["where"] = {"subset": "ranked"}
    named_plan = compile_project(
        Project.model_validate(named), application_registries(), source_runs=(next(iter(ranks.values())).key,),
    )
    assert named_plan.requests == plan.requests
    assert named_plan.subsets["default", "baseline", "subject"].source.origin == ValueSource(
        "document", "ranked", "/rule",
    )
    sources, = named_plan.sources.values()
    assert sources["/inputs/subject/where"] == ValueSource("document", "ranked", "/rule")
    assert "/inputs/subject" not in sources

    named["sweep"] = {"rows": {
        "default": {},
        "reverse": {"patches": {"documents.ranked.payload.rule": {"value": "highest 2 train_loss per seed"}}},
    }}
    varied = Project.model_validate(named)
    unnamed_plan = compile_project(varied, application_registries())
    named_key = next(run.key for run in unnamed_plan.runs if (run.key.variant, run.kind) == ("reverse", "evaluate"))
    projected = compile_project(varied, application_registries(), source_runs=(named_key,))
    origin = ValueSource("variant", "reverse", "/documents/ranked/payload/rule", variant="reverse")
    assert projected.sources[named_key]["/inputs/subject/where"] == origin
    review = PlanRequests.from_plan(unnamed_plan)
    restored, scope = load_plan_requests(dump_plan_requests(review, ("reverse",)), application_registries())
    assert scope == ("reverse",)
    assert list(restored.subset_sources) == [("reverse", "baseline", "subject")]
    assert restored.subset_sources["reverse", "baseline", "subject"].origin == origin

    added = deepcopy(raw)
    axes = added["steps"]["train"]["sweep"]["axes"]
    axes["seed"]["values"]["three"] = {
        "value": 3, "patches": {"seed": {"value": 3}},
    }
    larger = evaluation_ranks(compile_project(Project.model_validate(added), application_registries()))
    assert len(larger) == 6
    assert all(larger[key].request_id == run.request_id for key, run in ranks.items())

    changed = deepcopy(raw)
    changed["steps"]["train"]["sweep"]["exceptions"] = {
        "longer-task-for-one": {"where": {"rule": "seed=one"}, "patches": {
            "documents.task.payload.fixed_steps": {"value": 81},
        }},
    }
    revised = compile_project(Project.model_validate(changed), application_registries())
    assert not revised.diagnostics, revised.diagnostics
    current = evaluation_ranks(revised)
    assert set(current) == set(ranks)
    assert all((run.request_id != current[key].request_id) == (run.coordinates["seed"].value_id == "one")
               for key, run in ranks.items())

    where = raw["steps"]["baseline"]["inputs"]["subject"]["where"]
    for per in ("unknown", "seed, seed"):
        where["rule"] = f"lowest 2 train_loss per {per}"
        invalid = compile_project(Project.model_validate(raw), application_registries())
        assert [problem.path for problem in invalid.diagnostics] == ["inputs.subject.where.rule"]
    where["rule"] = "lowest 2 train_loss per seed, rate"
    invalid = compile_project(Project.model_validate(raw), application_registries())
    diagnostic, = invalid.diagnostics
    assert diagnostic.path == "inputs.subject.where.rule"
    where["rule"] = "lowest 1 train_loss per seed, rate"
    multiple_axes = compile_project(Project.model_validate(raw), application_registries())
    assert not multiple_axes.diagnostics
    assert len(evaluation_ranks(multiple_axes)) == 4
    assert all(set(run.coordinates) == {"seed", "rate"} for run in evaluation_ranks(multiple_axes).values())
    where["rule"] = "lowest 1 train_loss per rate, seed"
    reordered_axes = compile_project(Project.model_validate(raw), application_registries())
    assert reordered_axes.requests == multiple_axes.requests

    where["rule"] = "lowest 2 train_loss per seed"
    del raw["steps"]["baseline"]["sweep"]
    invalid = compile_project(Project.model_validate(raw), application_registries())
    diagnostic, = invalid.diagnostics
    assert diagnostic.path == "inputs.subject.where.rule"


def test_saved_grouped_best_binds_and_freezes_each_group(inline_host, tmp_path, monkeypatch, backend_at):
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    inline_host.policy(compute=1)
    folders = ProjectFolderService(tmp_path / "projects", application_registries())
    state = backend_at(folders.root)
    jobs = JobService(inline_host, new_application_registry_bundle())
    service = ProjectPlanService(folders, jobs)
    project = "grouped-best"
    raw = grouped_project()
    trial_ids = list(raw["documents"]["task"]["payload"]["validation_trials"])[:2]
    raw["steps"]["baseline"]["base"]["inline"]["params"]["trial_set"] = {"kind": "conditions", "ids": trial_ids}
    save_project(folders.root / project, Project.model_validate(raw))
    saved = folders.read_plan(project, revision=None)
    assert not saved.plan.diagnostics, saved.plan.diagnostics
    trains = [run for run in saved.plan.runs if run.kind == "train"]
    ranks = evaluation_ranks(saved.plan)
    groups = saved.plan.subsets["default", "baseline", "subject"].rank_groups
    source_key = ("default", "baseline", "subject")
    before_origin = ValueSource("step", "baseline", "/inputs/subject/where/rule", step="baseline")
    after_origin = ValueSource("step", "baseline", "/inputs/subject/where/bound_ranks", step="baseline")
    root = folders.root / project
    baseline = tmp_path / "best.json"
    before_review = _rank_review(state, root, baseline, saved.plan)
    assert before_review.subset_sources[source_key].origin == before_origin
    assert before_review.subset_sources[source_key].producer_step == "train"
    assert not before_review.subset_sources[source_key].rows
    named_keys = tuple(run.key for run in ranks.values())
    named_plan = service.read(project, revision=saved.revision, source_runs=named_keys).settled.plan
    assert set(named_plan.sources) == set(named_keys)
    for run in ranks.values():
        input_ = run.inputs["subject"]
        expected = [
            (key, next(train.request_id for train in trains if train.key == key))
            for key in input_.candidates
        ]
        binding, = decode_request(
            before_review.requests[run.request_id], before_review.documents.__getitem__,
        ).inputs["subject"]
        reference = binding.reference
        assert isinstance(reference, BestRank)
        assert [item.request_id for item in reference.candidates] == [request_id for _, request_id in expected]
        origins = named_plan.sources[run.key]
        assert origins["/inputs/subject/where"] == before_origin
        assert "/inputs/subject" not in origins

    release = tmp_path / "release"
    gate = inline_job("gate", held_until_released(release),
                   project=project)
    admit(inline_host, token("gate"), gate)
    wait_until(lambda: job_row(inline_host, gate.id, "running"))
    runs = [*trains, *ranks.values()]
    submitted = jobs.admit_plan(folders, saved, run_keys=tuple(run.key for run in trains), token=token("grouped-trains"))
    bound = tmp_path / "bound"
    bound_gate = inline_job("bound-gate", held_until_released(bound), project=project)
    admit(inline_host, token("bound-gate"), bound_gate)
    ranked_items = jobs.admit_plan(
        folders, saved, run_keys=tuple(run.key for run in ranks.values()), token=token("grouped"),
    ).items
    assert [item.disposition for item in submitted.items] == ["admitted"] * len(trains)
    ids = {run.key: item.job_id for run, item in zip(trains, submitted.items, strict=True)}
    by_key = {item.run_key: item.job_id for item in ranked_items if item.disposition == "admitted"}
    ids |= {run.key: by_key[plan_attempt_key(run.key)] for run in ranks.values()}
    for run in ranks.values():
        row = job_row(inline_host, ids[run.key], "queued")
        sources = [ids[key] for key in run.inputs["subject"].candidates]
        assert {edge["job_id"] for edge in row["edges"]} == set(sources)
        assert len(sources) == 2 and all(not edge["satisfied"] for edge in row["edges"])
    release.touch()
    wait_until(lambda: job_row(inline_host, bound_gate.id, "running"))
    try:
        waiting = service.read(project, revision=saved.revision).evaluations.standings
        chosen = {key: standing.latest.bound().producer_job_id for key, standing in waiting.items()}
    finally:
        bound.touch()
    assert set(chosen.values()) == {ids[run.key] for run in trains}, chosen
    for run in runs:
        row = ended(inline_host, ids[run.key])
        assert row["state"] == "succeeded", row["outcome"]
    view = SuccessView(ImmutableArtifactBlobProvider(saved.store_path))
    scores = {
        run.key: final_metric_score(view.store, view.read_attempt(ids[run.key]).receipt, run.request_id, "train_loss")
        for run in trains
    }

    restart(inline_host)
    checked = service.read(project, revision=saved.revision)
    response = service.response(checked, include_window_map=True)
    subset = next(step for step in response.window_map.steps if step.step_id == "baseline").inputs[0].subset
    assert tuple(subset.ranks) == tuple(ranks)
    assert [(item.coordinates, tuple(item.ranks)) for item in subset.rank_groups] == [
        (group.coordinates, group.ranks) for group in groups
    ]
    assert {row.result.validity.state for row in response.window_map.evaluations} == {"current"}
    bindings = {
        row.key.row: checked.evaluations.detail(RunKey(row.key.variant, row.key.step, row.key.row)).bound_subject
        for row in response.window_map.evaluations
    }
    expected = {}
    snapshots = []
    for group in groups:
        candidates = ranks[group.ranks[0]].inputs["subject"].candidates
        winners = sorted(candidates, key=scores.__getitem__)
        digests = set()
        for key, winner in zip(group.ranks, winners, strict=True):
            run = ranks[key]
            bound_subject = bindings[run.key.row]
            assert bound_subject.key == key and bound_subject.row == winner.row
            assert bound_subject.producer_job_id == ids[winner] and bound_subject.completed_updates == 4
            proof, = view.read_attempt(ids[run.key]).receipt.inputs["subject"]
            assert len(proof.evaluation_subject.ranked_candidates) == 2
            assert [view.read_receipt(claim.receipt).attempt for claim in proof.evaluation_subject.ranked_candidates] == [
                ids[candidate] for candidate in candidates
            ]
            digests.add(bound_subject.selection_sha256)
            expected[key] = winner
        digest, = digests
        snapshots.append(digest)
    assert len(set(snapshots)) == 2

    ranked = ranks[groups[0].ranks[0]]
    success = view.read_attempt(ids[ranked.key])
    (bound,) = success.receipt.inputs["subject"]
    decoded = decode_request(saved.plan.requests[ranked.request_id], saved.plan.documents.__getitem__)
    closure = ReceiptClosure(view.store).walk(StoreClosureRef(
        roots=(ReceiptRoot(receipt=success.ref),), include_ancestry=True,
    ))
    for candidate in bound.evaluation_subject.ranked_candidates:
        assert candidate.receipt in closure and view.read_receipt(candidate.receipt).request.object in closure
    primary, other = bound.evaluation_subject.ranked_candidates
    changed = bound.evaluation_subject.model_copy(update={"ranked_candidates": (other, other)})
    with pytest.raises(ValueError, match="different candidate"):
        evaluation_subject_objects(
            view.store, decoded, decoded.inputs["subject"][0], bound.model_copy(update={"evaluation_subject": changed}),
        )
    every_condition = decoded.spec.model_copy(update={"params": decoded.spec.params | {"trial_set": {"kind": "every_condition"}}})
    with pytest.raises(ValueError, match="authored selection"):
        evaluation_subject_objects(view.store, replace(decoded, spec=every_condition), decoded.inputs["subject"][0], bound)
    with jobs.read_evaluation_result(store=saved.store_path, job_id=ids[ranked.key]).open() as states:
        assert states.data("trial").tolist() == trial_ids == list(ranked.evaluation_trials)

    attempts = [ids[run.key] for run in reversed(tuple(ranks.values()))]
    body = StudioSubsetToRowsRequest(revision=saved.revision, variant="default", step="baseline", input="subject", attempts=attempts)
    with pytest.raises(ProjectFolderInvalid, match="every Best rank"):
        service.subset_to_rows(project, body.model_copy(update={"attempts": attempts[1:]}))
    recipe = service.subset_to_rows(project, body)
    snapshot = folders.read(project, revision=folders.patch(project, StudioProjectPatchBatch(revision=recipe.revision, files=recipe.files)).revision)
    rows = snapshot.project.steps["baseline"].inputs["subject"].where.bound_ranks
    assert [(row.key, row.variant, row.row) for row in rows] == [
        (key, winner.variant, winner.row) for key, winner in expected.items()
    ]
    frozen = folders.read_plan(project, revision=snapshot.revision)
    fixed = evaluation_ranks(frozen.plan)
    assert tuple(fixed) == tuple(ranks)
    after_review = _rank_review(state, root, tmp_path / "rows.json", frozen.plan)
    frozen_source = after_review.subset_sources[source_key]
    assert (frozen_source.origin, frozen_source.rows) == (after_origin, tuple(rows))
    tampered = json.loads((tmp_path / "rows.json").read_bytes())
    (subset,) = tampered["subset_sources"]
    first, second, *_ = subset["source"]["rows"]
    first["row"] = second["row"]
    with pytest.raises(ValueError, match="Invalid subset source for"):
        load_plan_requests(json.dumps(tampered).encode(), application_registries())
    changes = diff_plan_requests(before_review, after_review)
    assert changes == diff_plan_requests(saved.plan, frozen.plan)
    named_plan = service.read(project, revision=snapshot.revision, source_runs=named_keys).settled.plan
    assert set(named_plan.sources) == set(named_keys)
    code, out, err = command(state, "plan", root, "--check", baseline, "--json")
    assert code == 1, err
    reviewed = json.loads(out)["review"]
    assert len([item for item in reviewed if item["state"] == "changed"]) == len(fixed)
    for key, run in fixed.items():
        assert run.key == ranks[key].key and run.request_id != ranks[key].request_id
        assert run.inputs["subject"].producer == expected[key]
        assert run.coordinates["seed"] == ranks[key].coordinates["seed"]
        binding, = decode_request(
            after_review.requests[run.request_id], after_review.documents.__getitem__,
        ).inputs["subject"]
        assert isinstance(binding.reference, ProductRef)
        assert binding.reference.request_id == next(train.request_id for train in trains if train.key == expected[key])
        assert changes[run.key] == ElementChange(
            "changed", "inputs.subject", before_source=before_origin, after_source=after_origin,
        )
        entry = next(item for item in reviewed if item["request_id"] == run.request_id)
        assert entry["path"] == "inputs.subject"
        assert entry["before_source"]["path"] == before_origin.path
        assert entry["after_source"]["path"] == after_origin.path
        sources = named_plan.sources[run.key]
        assert sources["/inputs/subject/where"] == after_origin
        winner = expected[key]
        assert sources["/inputs/subject"] == ValueSource(
            "upstream", winner.step, step=winner.step, variant=winner.variant, row=winner.row,
        )
    key = groups[-1].ranks[0]
    evaluated, = jobs.admit_plan(folders, frozen, run_keys=(fixed[key].key,), token=token("frozen")).items
    assert evaluated.disposition == "admitted"
    wait_until(lambda: job_row(inline_host, evaluated.job_id, "succeeded"))
    fresh = SuccessView(view.store).read_attempt(evaluated.job_id)
    assert fresh.receipt.effective == view.read_attempt(ids[ranks[key].key]).receipt.effective
