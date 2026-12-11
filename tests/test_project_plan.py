import pytest
from pydantic import ValidationError

from feedbax.builtins.training import StandardTrainingSettings
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.project import Project
from feedbax.contracts.project_inputs import BoundRank, SubsetTerms, subset_to_rows
from feedbax.planner.project_plan import RunKey, compile_project
from feedbax.contracts.project_resolution import ResolutionCode
from feedbax.contracts.project_sweep import (
    model_field_path,
    SweepInputMember,
    axis_to_list,
    expand_sweep,
    sweep_to_rows,
)
from feedbax.contracts.request_identity import decode_request, encode_request
from feedbax.contracts.request_refs import BatchMember, InputMember, LastMember, ProductRef
from feedbax.contracts.request_specs import DocumentTrainingRequestSpec
from feedbax.compiler.model_document import complete_model_fields
from tests.support.application_registry import application_registries
from tests.support.incremental_compile import Incremental
from tests.support.managed_train_fixture import (
    managed_evaluation_step,
    managed_train_payload,
    managed_train_project,
)


LEARNING_RATE = "settings.optimizer.learning_rate.value"


def _project_data():
    data = managed_train_project().model_dump(mode="json", by_alias=True, exclude_unset=True)
    fit = data["steps"].pop("train")
    fit["base"]["inline"]["seed"] = 0
    data["steps"] = {"fit": fit, "evaluate": managed_evaluation_step("fit")}
    return data


def _expected_train():
    payload = managed_train_payload() | {"seed": 0}
    payload["settings"] = StandardTrainingSettings.model_validate(payload["settings"]).model_dump(mode="json")
    spec = DocumentTrainingRequestSpec.model_validate(payload)
    documents = spec.trial_documents
    model = complete_model_fields(documents.model, application_registries().components)
    return encode_request(spec.model_copy(update={"trial_documents": documents.model_copy(update={"model": model})}), {})


def test_a_train_and_its_evaluation_plan_before_any_results():
    plan = compile_project(Project.model_validate(_project_data()), application_registries())
    assert not plan.diagnostics
    train, evaluation = plan.runs
    assert train.key == RunKey("default", "fit", "default")
    expected = _expected_train()
    assert (train.request_id, plan.requests[train.request_id]) == (expected.id, expected.data)
    assert evaluation.key == RunKey("default", "evaluate", "default")
    assert evaluation.inputs["subject"].producer == train.key

    train_request = decode_request(plan.requests[train.request_id], plan.documents.__getitem__)
    evaluation_request = decode_request(
        plan.requests[evaluation.request_id], plan.documents.__getitem__
    )
    assert train_request.kind == "train" and train_request.inputs == {}
    assert evaluation_request.kind == "evaluate" and evaluation_request.id == evaluation.request_id
    assert evaluation_request.inputs == {
        "subject": (
            InputMember(
                key="default",
                reference=ProductRef(
                    request_id=train.request_id,
                    role="checkpoint",
                    select=LastMember(),
                ),
            ),
        ),
    }


def test_named_document_difference_reaches_steps_based_on_it_and_updates_memoized_sources():
    data = _project_data()
    data["steps"]["sibling"] = {"label": "Sibling", "kind": "train", "base": {"step": "fit"}}
    data["steps"]["fit"]["sweep"] = {
        "axes": {"seed": {"values": {"fixed": {"patches": {"seed": {"value": 2}}}}}},
    }
    project = Project.model_validate(data)
    incremental = Incremental()
    first = incremental(project, application_registries())
    fit = next(run for run in first.runs if run.key.step == "fit")
    sibling = next(run for run in first.runs if run.key.step == "sibling")
    keys = [fit.key, sibling.key]
    assert first.document_users("default", "point-mass") == {"fit", "sibling"}

    path = "/interior/components/plant/fields/mass"
    data["documents"]["point-mass-2"] = {
        "label": "Point mass 2",
        "schema": data["documents"]["point-mass"]["schema"], "base": {"document": "point-mass"},
        "differences": {path: {"value": 3}},
    }
    slots = data["steps"]["fit"]["base"]["inline"]["trial_documents"]
    slots["model"] = {"document": "point-mass-2"}
    scoped = Project.model_validate(data)
    plan = incremental(scoped, application_registries(), source_runs=keys)
    assert plan == compile_project(scoped, application_registries(), source_runs=keys)
    requests = {run.key: run.request_id for run in plan.runs}
    assert requests[fit.key] != fit.request_id
    assert requests[sibling.key] != sibling.request_id
    assert plan.document_users("default", "point-mass-2") == {"fit", "sibling"}
    slot = "/payload/trial_documents/model"
    for key in keys:
        source = plan.sources[key][slot + path]
        assert (source.kind, source.name) == ("document", "point-mass-2")
    assert plan.selected_definitions[fit.key].payload["seed"] == 2

    data["documents"]["point-mass"]["payload"]["interior"]["components"]["plant"]["fields"]["mass"] = 4
    slots["model"] = {"document": "point-mass"}
    del data["documents"]["point-mass-2"]
    shared = Project.model_validate(data)
    plan = incremental(shared, application_registries(), source_runs=keys)
    assert plan == compile_project(shared, application_registries(), source_runs=keys)
    assert plan.sources[fit.key][slot + path].name == "point-mass"


@pytest.mark.parametrize("held", ["document_overrides", "model_attachments", "inline", "delta"])
def test_a_step_that_holds_a_model_difference_is_refused(held):
    data = _project_data()
    fit = data["steps"]["fit"]
    if held == "inline":
        fit["base"]["inline"]["model_attachments"] = {}
    elif held == "delta":
        fit["deltas"] = [{"layer_id": "edit", "patches": [{"op": "add", "path": "model_attachments", "value": {}}]}]
    else:
        fit[held] = {}
    with pytest.raises(ValidationError):
        Project.model_validate(data)


def test_a_project_variant_changes_a_model_through_a_document_only():
    data = _project_data()
    mass = model_field_path(ModelAddress.model_validate({
        "composites": [], "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
    }))
    data["sweep"] = {"rows": {"base": {}, "heavy": {"patches": {f"steps.fit.{mass}": {"value": 2.0}}}}}
    plan = compile_project(Project.model_validate(data), application_registries())
    (problem,) = plan.diagnostics
    assert (problem.code, problem.variant, problem.step) == (ResolutionCode.INVALID_SWEEP, "heavy", "fit")
    assert {run.key.variant for run in plan.runs} == {"base"}


def test_fanout_selects_rows_and_requires_a_valid_static_subject():
    data = _project_data()
    fit = data["steps"]["fit"]
    fit["requires"] = ["seed"]
    fit["base"]["inline"]["seed"] = None
    fit["sweep"] = {
        "axes": {
            "seed": {
                "values": {
                    "a": {"patches": {"seed": {"value": 1}}},
                    "b": {"patches": {"seed": {"value": 2}}},
                }
            }
        }
    }
    evaluation = data["steps"]["evaluate"]
    ambiguous = compile_project(Project.model_validate(data), application_registries())
    [problem] = ambiguous.diagnostics
    assert (problem.step, problem.row, problem.path) == ("evaluate", "default", "inputs.subject")

    evaluation["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    assert len(plan.runs) == len(plan.requests) == 4
    producers = {run.key: run for run in plan.runs if run.kind == "train"}
    for run in (run for run in plan.runs if run.kind == "evaluate"):
        selected = run.inputs["subject"]
        producer = producers[selected.producer]
        assert run.coordinates["seed"] == producer.coordinates["seed"]
        assert run.input_axes["subject"].carries == ("seed",)
        assert selected.member.reference == ProductRef(
            request_id=producer.request_id, role="checkpoint", select=LastMember()
        )


def _chained_train_data():
    data = _project_data()
    steps = data["steps"]
    del steps["evaluate"]
    steps["fit"]["sweep"] = {
        "axes": {
            "seed": {
                "values": {
                    "a": {"label": "Replicate", "patches": {"seed": {"value": 1}}},
                    "b": {"label": "Replicate", "patches": {"seed": {"value": 2}}},
                }
            }
        },
        "rows": {"manual": {"patches": {"seed": {"value": 99}}}},
    }
    for name in ("flat", "rewarm"):
        steps[name] = {
            "label": "Train",
            "kind": "train",
            "base": {"step": "fit"},
            "inputs": {"checkpoint": {"step": "fit", "checkpoint": "last"}},
            "deltas": [{"layer_id": "initialize", "patches": [
                {"path": "checkpoint_initialization", "op": "add", "value": "initialize_from"},
            ]}],
        }
    steps["flat"]["sweep"] = {
        "axes": {
            "rate": {
                "values": {
                    "fast": {"patches": {LEARNING_RATE: {"value": 0.001}}},
                    "slow": {"patches": {LEARNING_RATE: {"value": 0.0001}}},
                }
            }
        }
    }
    steps["rewarm"]["deltas"] += [
        {"layer_id": "rewarm", "patches": [
            {"path": "training_config.n_batches", "value": 50},
        ]}
    ]
    return data


def test_train_continuation_from_an_exact_update_reads_that_checkpoint_of_each_parent_run():
    """A Train step started at update 500 of another must read that update, not the parent's last checkpoint."""
    data = _chained_train_data()
    data["steps"]["fit"]["base"]["inline"]["training_config"]["n_batches"] = 600
    data["steps"]["flat"]["inputs"]["checkpoint"] = {"step": "fit", "checkpoint": {"at": 500}}
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    continued = [run for run in plan.runs if run.key.step == "flat"]
    assert continued
    for run in continued:
        request = decode_request(plan.requests[run.request_id], plan.documents.__getitem__)
        (member,) = request.inputs["checkpoint"]
        parent = next(item for item in plan.runs if item.key == run.inputs["checkpoint"].producer)
        assert member.reference == ProductRef(request_id=parent.request_id, role="checkpoint", select=BatchMember(batch=500))


def test_chained_train_pairs_named_and_generated_rows_before_and_after_suffix_edit():
    data = _chained_train_data()
    data["sweep"] = {
        "rows": {
            "baseline": {},
            "alternate": {
                "patches": {
                    "steps.fit.base.inline.training_config.n_batches": {"value": 40},
                }
            },
        }
    }
    incremental = Incremental()
    selected = RunKey("alternate", "flat", "rate=fast--seed=b")
    before = incremental(Project.model_validate(data), application_registries(), source_runs=[selected])
    assert not before.diagnostics
    runs = {run.key: run for run in before.runs}
    assert len(runs) == 2 * (3 + 5 + 3)
    for run in runs.values():
        if run.key.step == "fit":
            assert not run.inputs
            continue
        parent_row = f"seed={run.coordinates['seed'].value_id}" if run.coordinates else "manual"
        parent = runs[RunKey(run.key.variant, "fit", parent_row)]
        checkpoint = run.inputs["checkpoint"]
        assert checkpoint.producer == parent.key
        request = decode_request(before.requests[run.request_id], before.documents.__getitem__)
        assert request.inputs == {
            "checkpoint": (
                InputMember(
                    key=parent_row,
                    reference=ProductRef(
                        request_id=parent.request_id, role="checkpoint", select=LastMember()
                    ),
                ),
            )
        }
    source = before.sources[selected]["/inputs/checkpoint"]
    assert (source.step, source.variant, source.row) == ("fit", "alternate", "seed=b")

    data["steps"]["flat"]["sweep"]["exceptions"] = {
        "extend": {
            "where": {"rule": "seed=b rate=fast"},
            "patches": {
                "training_config.n_batches": {"value": 80},
            },
        }
    }
    edited = Project.model_validate(data)
    after = incremental(edited, application_registries(), source_runs=[selected])
    assert after == compile_project(edited, application_registries(), source_runs=[selected])
    assert not after.diagnostics
    assert {run.key for run in after.runs} == set(runs)
    assert {
        run.key for run in after.runs if run.request_id != runs[run.key].request_id
    } == {RunKey(variant, "flat", selected.row) for variant in before.variants}


def test_chained_train_requires_a_row_match_or_explicit_checkpoint_mapping():
    data = _chained_train_data()
    del data["steps"]["rewarm"]
    flat = data["steps"]["flat"]
    flat["sweep"]["axes"]["seed"] = None
    flat["sweep"]["inherit_rows"] = False
    plan = compile_project(Project.model_validate(data), application_registries())
    assert {
        (problem.step, problem.variant, problem.row, problem.path) for problem in plan.diagnostics
    } == {
        ("flat", "default", f"rate={rate}", "inputs.checkpoint") for rate in ("fast", "slow")
    }
    assert all(problem.code == ResolutionCode.BAD_REFERENCE for problem in plan.diagnostics)
    assert all(run.key.step != "flat" for run in plan.runs)

    flat["inputs"]["checkpoint"]["where"] = {"clauses": [{"seed": [{"id": "b", "label": "b"}]}]}
    flat["sweep"]["axes"]["parent"] = {"input": "checkpoint"}
    mapped = compile_project(Project.model_validate(data), application_registries())
    assert not mapped.diagnostics
    parents = [
        run.inputs["checkpoint"].producer.row for run in mapped.runs if run.key.step == "flat"
    ]
    assert sorted(parents) == ["seed=b", "seed=b"]


def test_checkpoint_subset_pairs_surviving_ids_even_with_one_candidate():
    data = _chained_train_data()
    rewarm_step = data["steps"]["rewarm"]
    rewarm_step["base"]["step"] = "flat"
    rewarm_step["inputs"]["checkpoint"]["step"] = "flat"
    rewarm_step["deltas"] = [layer for layer in rewarm_step["deltas"] if layer["layer_id"] != "initialize"]
    checkpoint = data["steps"]["flat"]["inputs"]["checkpoint"]
    checkpoint["where"] = {"rule": "seed=b"}
    incremental = Incremental()
    plan = incremental(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    flat = [run for run in plan.runs if run.key.step == "flat"]
    assert {run.key.row for run in flat} == {"rate=fast--seed=b", "rate=slow--seed=b"}
    assert [row for row in plan.rows if row.key.step == "flat"] == flat
    assert all(run.inputs["checkpoint"].producer.row == "seed=b" for run in flat)
    rewarm = [run for run in plan.runs if run.key.step == "rewarm"]
    assert [row for row in plan.rows if row.key.step == "rewarm"] == rewarm
    assert [run.inputs["checkpoint"].producer for run in rewarm] == [run.key for run in flat]

    checkpoint["where"] = {"clauses": [{"seed": [{"id": "b", "label": "b"}]}]}
    explicit = incremental(Project.model_validate(data), application_registries())
    assert explicit == compile_project(Project.model_validate(data), application_registries())
    assert not explicit.diagnostics
    flat = [run for run in explicit.runs if run.key.step == "flat"]
    assert {run.key.row for run in flat} == {"rate=fast--seed=b", "rate=slow--seed=b"}
    assert all(run.inputs["checkpoint"].producer.row == "seed=b" for run in flat)


def test_only_an_unswept_checkpoint_defaults_across_suffix_local_axes():
    data = _chained_train_data()
    prefix = data["steps"]["fit"]
    del prefix["sweep"]["rows"]
    del prefix["sweep"]["axes"]["seed"]["values"]["b"]
    data["steps"]["flat"]["sweep"]["axes"]["seed"] = {
        "values": {"a": None, "new": {"patches": {"seed": {"value": 2}}}}
    }
    plan = compile_project(Project.model_validate(data), application_registries())
    assert {problem.row for problem in plan.diagnostics} == {
        "rate=fast--seed=new", "rate=slow--seed=new"
    }
    assert all(problem.step == "flat" for problem in plan.diagnostics)
    assert all(run.key.step != "flat" for run in plan.runs)

    del prefix["sweep"]
    del data["steps"]["flat"]["sweep"]["axes"]["seed"]
    default = compile_project(Project.model_validate(data), application_registries())
    assert not default.diagnostics
    flat = [run for run in default.runs if run.key.step == "flat"]
    assert {run.key.row for run in flat} == {"rate=fast", "rate=slow"}
    assert all(run.inputs["checkpoint"].producer == RunKey("default", "fit", "default") for run in flat)


def test_invalid_row_is_diagnosed_without_rebinding_the_consumer():
    data = _project_data()
    data["steps"]["fit"]["sweep"] = {
        "rows": {
            "good": {},
            "bad": {"patches": {"seed": {"value": "text"}}},
        }
    }
    plan = compile_project(Project.model_validate(data), application_registries())
    assert [run.key for run in plan.runs] == [RunKey("default", "fit", "good")]
    invalid, dependent = plan.diagnostics
    assert (invalid.code, invalid.step, invalid.row, invalid.path) == (
        ResolutionCode.INVALID_PAYLOAD,
        "fit",
        "bad",
        "payload.seed",
    )
    assert (dependent.step, dependent.path) == ("evaluate", "inputs.subject")


def test_an_invalid_setting_inside_a_class_is_diagnosed_at_its_field_not_its_class():
    data = _project_data()
    data["steps"]["fit"]["base"]["inline"]["settings"]["optimizer"] = {"type": "adam", "b1": "text"}
    plan = compile_project(Project.model_validate(data), application_registries())
    assert ("fit", "payload.settings.optimizer.b1") in {(problem.step, problem.path) for problem in plan.diagnostics}


def test_duplicate_specs_share_one_request_without_losing_run_keys():
    data = _project_data()
    del data["steps"]["evaluate"]
    expected_train = _expected_train().id
    data["steps"]["fit"]["sweep"] = {
        "rows": {"repeat": {"label": "Again"}, "original": {"label": "First"}}
    }
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    assert [run.label for run in plan.runs] == ["Again", "First"]
    assert {run.key.row for run in plan.runs} == {"repeat", "original"}
    assert set(plan.requests) == {expected_train}


def test_variants_keep_run_keys_separate_and_deduplicate_unchanged_requests():
    data = _project_data()
    expected_train = _expected_train().id
    data["sweep"] = {
        "rows": {
            "base": {},
            "copy": {},
            "seed8": {"patches": {"steps.fit.base.inline.seed": {"value": 8}}},
        }
    }
    project = Project.model_validate(data)
    requested = RunKey("seed8", "fit", "default")
    plan = compile_project(project, application_registries(), source_runs=[requested])
    assert not plan.diagnostics
    runs = {run.key: run for run in plan.runs}
    assert len(runs) == 6
    assert len(plan.requests) == 4
    assert runs[RunKey("base", "fit", "default")].request_id == expected_train
    assert runs[RunKey("copy", "fit", "default")].request_id == expected_train
    for variant in ("base", "copy", "seed8"):
        evaluation = runs[RunKey(variant, "evaluate", "default")]
        assert evaluation.inputs["subject"].producer == RunKey(variant, "fit", "default")
    assert set(plan.sources) == {requested}
    seed = plan.sources[requested]["/payload/seed"]
    assert (seed.kind, seed.variant, seed.path) == (
        "variant",
        "seed8",
        "/steps/fit/base/inline/seed",
    )
    assert compile_project(project, application_registries()).sources == {}

    data["steps"]["evaluate"]["inputs"]["subject"]["variants"] = ["base", "seed8"]
    data["steps"]["evaluate"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    cross = compile_project(Project.model_validate(data), application_registries())
    assert not cross.diagnostics
    for variant in ("base", "copy", "seed8"):
        readers = [
            run for run in cross.runs if (run.key.variant, run.kind) == (variant, "evaluate")
        ]
        assert [reader.inputs["subject"].member.key for reader in readers] == [
            "base/default",
            "seed8/default",
        ]
    project = Project.model_validate(data)
    evaluation = project.steps["evaluate"]
    evaluation.sweep = sweep_to_rows(
        evaluation.sweep,
        inputs={"subject": [SweepInputMember("base/default"), SweepInputMember("seed8/default")]},
    )
    assert compile_project(project, application_registries()) == cross


def test_generated_variant_ids_can_be_named_in_references():
    data = _project_data()
    data["sweep"] = {"axes": {"seed": {"path": "steps.fit.base.inline.seed", "values": [1, 2]}}}
    project = Project.model_validate(data)
    first, second = expand_sweep(project.sweep)
    data["steps"]["evaluate"]["inputs"]["subject"]["variants"] = [first.id]
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    [reader] = [run for run in plan.runs if run.key == RunKey(second.id, "evaluate", "default")]
    assert reader.inputs["subject"].producer.variant == first.id


def test_axis_clauses_choose_current_rows_and_rank_binding_keeps_exact_keys():
    from tests.support.saved_update_series import definition

    data = definition("last")
    data["steps"]["train"]["sweep"] = {
        "axes": {
            "seed": {
                "values": {
                    name: {"patches": {"settings.optimizer.learning_rate.value": {"value": value}}}
                    for name, value in (("a", .001), ("b", .002), ("c", .003))
                }
            }
        }
    }
    evaluation = data["steps"]["baseline"]
    evaluation["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    reference = evaluation["inputs"]["subject"]
    reference["where"] = {
        "rule": "seed=a,c",
        "clauses": [{"seed": [{"id": key, "label": key} for key in ("c", "a")]}],
    }
    plan = compile_project(Project.model_validate(data), application_registries())
    assert not plan.diagnostics
    evaluation_runs = [run for run in plan.runs if run.kind == "evaluate"]
    assert [run.coordinates["seed"].value_id for run in evaluation_runs] == ["a", "c"]
    subset = plan.subsets["default", "baseline", "subject"]
    assert subset.candidates == 3
    assert tuple(key.row for key in subset.members) == ("seed=a", "seed=c")

    data["documents"]["selected"] = {"label": "Selected", "schema": "subset", "payload": reference["where"]}
    reference["where"] = {"subset": "selected"}
    named = compile_project(Project.model_validate(data), application_registries())
    assert named.runs == plan.runs and named.requests == plan.requests
    assert named.subsets["default", "baseline", "subject"].document == "selected"

    measured = SubsetTerms.model_validate({"rule": "lowest 1 train_loss"})
    reference["where"] = measured.model_dump(exclude_unset=True)
    ranked = compile_project(Project.model_validate(data), application_registries())
    assert not ranked.diagnostics, ranked.diagnostics
    assert ranked.subsets["default", "baseline", "subject"].ranks == ("rank-1",)
    reference["where"] = subset_to_rows(measured, [
        BoundRank(key="rank-1", variant="default", row="seed=c"),
    ]).model_dump(exclude_unset=True)
    frozen = compile_project(Project.model_validate(data), application_registries())
    assert not frozen.diagnostics
    [reader] = [run for run in frozen.runs if run.kind == "evaluate"]
    assert reader.inputs["subject"].producer.row == "seed=c"
    assert reader.inputs["subject"].member.key == "rank-1"
    reference["where"] = {"rule": "seed=typo"}
    [problem] = compile_project(Project.model_validate(data), application_registries()).diagnostics
    assert problem.path == "inputs.subject.where.rule"


def test_invalid_named_subset_problem_identifies_the_input_and_the_bad_field():
    data = _project_data()
    data["documents"]["picked"] = {
        "label": "Picked", "schema": "subset", "payload": {"rule": ["the submitted value"]},
    }
    data["steps"]["evaluate"]["inputs"]["subject"]["where"] = {"subset": "picked"}

    [problem] = compile_project(Project.model_validate(data), application_registries()).diagnostics

    assert problem.code == ResolutionCode.INVALID_DOCUMENT
    assert (problem.step, problem.document, problem.path) == ("evaluate", "picked", "inputs.subject.where")
    assert "the submitted value" not in problem.detail
    assert "https://" not in problem.detail


def test_sweep_conversions_preserve_requests_and_editing_keeps_run_identity():
    data = _project_data()
    data["steps"]["fit"]["sweep"] = {
        "axes": {
            "seed": {
                "path": "seed",
                "sampler": {"distribution": "test", "seed": 5, "count": 2},
                "draws": {"first": 3, "second": 4},
            },
        }
    }
    data["steps"]["evaluate"]["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    project = Project.model_validate(data)
    before = compile_project(project, application_registries())
    assert not before.diagnostics
    sweep = project.steps["fit"].sweep
    listed = axis_to_list(sweep.axes["seed"])
    project.steps["fit"].sweep = sweep_to_rows(sweep.model_copy(update={"axes": {"seed": listed}}))
    converted = compile_project(project, application_registries())
    assert converted == before
    listed.values["second"].patches["seed"].value = 9
    listed.values["second"].value = 9
    edited = compile_project(project, application_registries())
    assert not edited.diagnostics
    assert {run.key for run in edited.runs} == {run.key for run in before.runs}
    changed = {
        run.key
        for run, previous in zip(edited.runs, before.runs, strict=True)
        if run.request_id != previous.request_id
    }
    assert changed == {
        run.key for run in edited.runs if run.coordinates["seed"].value_id == "second"
    }


def test_exception_changes_only_selected_run_requests_and_exclusion_removes_run_key():
    data = _project_data()
    del data["steps"]["evaluate"]
    fit = data["steps"]["fit"]
    fit["sweep"] = {"axes": {"seed": {"path": "seed", "values": [1, 2, 3]}}}
    base = compile_project(Project.model_validate(data), application_registries())
    assert not base.diagnostics
    first, changed, excluded = base.runs
    fit["sweep"]["exceptions"] = {
        "replace_policy": {
            "where": {"rows": [changed.key.row]},
            "patches": {"training_config.batch_size": {"value": 7}},
        },
        "omit": {"where": {"rows": [excluded.key.row]}, "exclude": True},
    }
    amended = compile_project(Project.model_validate(data), application_registries())
    assert not amended.diagnostics
    assert len(amended.runs) == 2
    assert amended.runs[0] == first
    assert amended.runs[1].key == changed.key
    assert amended.runs[1].coordinates == changed.coordinates
    assert amended.runs[1].request_id != changed.request_id


def test_source_projection_uses_last_writer_and_only_the_requested_run_keys():
    data = _project_data()
    fit = data["steps"]["fit"]
    fit["deltas"] = [
        {
            "layer_id": "settings",
            "patches": [{"path": "training_config.batch_size", "value": 7}],
        }
    ]
    fit["sweep"] = {
        "axes": {
            "seed": {
                "values": {
                    "a": {"patches": {"seed": {"value": 1}}},
                    "b": {"patches": {"seed": {"value": 2}}},
                }
            }
        },
        "exceptions": {
            "retry": {
                "where": {"rows": ["seed=a"]},
                "patches": {"training_config.batch_size": {"value": 7}},
            }
        },
    }
    data["steps"]["child"] = {"label": "Child", "kind": "train", "base": {"step": "fit"}}
    data["steps"]["evaluate"]["inputs"]["subject"].update({"step": "child", "where": {"clauses": [{"seed": [{"id": "a", "label": "a"}]}]}})
    requested = RunKey("default", "child", "seed=a")
    consumer = RunKey("default", "evaluate", "default")
    project = Project.model_validate(data)
    plan = compile_project(project, application_registries(), source_runs=[requested, consumer])
    assert not plan.diagnostics
    assert set(plan.sources) == {requested, consumer}
    sources = plan.sources[requested]
    assert (
        sources["/payload/trial_documents/model/step_seconds"].kind,
        sources["/payload/trial_documents/model/step_seconds"].name,
        sources["/payload/trial_documents/model/step_seconds"].path,
    ) == ("document", "point-mass", "/step_seconds")
    seed = sources["/payload/seed"]
    assert (seed.kind, seed.step, seed.axis, seed.value) == ("sweep_value", "fit", "seed", "a")
    policy = sources["/payload/training_config/batch_size"]
    assert (policy.kind, policy.step, policy.name) == ("exception", "fit", "retry")
    bound = plan.sources[consumer]["/inputs/subject"]
    assert (bound.kind, bound.variant, bound.step, bound.row) == (
        "upstream",
        "default",
        "child",
        "seed=a",
    )
    without_sources = compile_project(project, application_registries())
    assert plan.runs == without_sources.runs and plan.requests == without_sources.requests


def _searched_extra(held_by_third: bool) -> Project:
    """`branching()` with an element `extra` that `wide` holds, Analyze card `third` that holds it when
    ``held_by_third``, and two Reports that each find it by searching the cards."""
    from tests.support.compile_projects import branching

    data = branching().model_dump(mode="json", by_alias=True, exclude_unset=True)
    extra = data["documents"]["velocity-analysis"]["payload"]["views"]["profile"] | {"label": "Extra"}
    wide = data["documents"]["wide-analysis"]
    wide["differences"]["/views/extra"] = {"value": extra}
    data["documents"]["third-analysis"] = wide | {
        "label": "Third", "differences": {"/views/extra": {"value": extra}} if held_by_third else {},
    }
    data["steps"]["third"] = data["steps"]["wide"] | {"label": "Third", "base": {"document": "third-analysis"}}
    searched = {"velocity_summary": {"step": "evaluate", "element": "extra", "product": "figure"}}
    data["steps"]["report"] |= {"inputs": searched}
    data["steps"]["report-2"] = data["steps"]["report"] | {"label": "Report 2"}
    return Project.model_validate(data)


def test_a_save_that_puts_a_searched_element_in_a_second_card_gives_each_searching_step_the_problem(tmp_path):
    """Caught: a step that found an element by searching the Analyze cards is carried past a save that puts the
    element in a second card, keeping its old card where a fresh compile states that two cards hold it."""
    from feedbax.project_folder import ProjectFolder
    from tests.support.saved_project import save_project

    def problems() -> set[str | None]:
        plan = folders.read_plan("searched", revision=folders.read("searched").revision).plan
        return {problem.step for problem in plan.diagnostics if problem.path == "inputs.velocity_summary.element"}

    save_project(tmp_path / "searched", _searched_extra(False))
    folders = ProjectFolder(tmp_path, application_registries())
    try:
        assert problems() == set()
        save_project(tmp_path / "searched", _searched_extra(True))
        assert problems() == {"report", "report-2"}
    finally:
        folders.close()
