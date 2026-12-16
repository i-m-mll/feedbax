"""Author the signed Evaluate fixture and observe one selected Analysis variable."""

from contextlib import closing
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from feedbax.contracts.analysis_document import ANALYSIS_SCHEMA
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.manifest import canonical_manifest_path, load_manifest
from feedbax.contracts.project import Project
from feedbax.contracts.rollout import ROLLOUT_TYPE
from feedbax.desktop.release import AppPaths
from feedbax.host import HostClient
from feedbax.host.job_completion import verify_bound_training_completion
from feedbax.jobs import JobService
from feedbax.persistence.array_container import ArrayContainerReader
from tests.support.application_registry import new_application_registry_bundle
from feedbax.persistence.canonical_evaluate import STATES_SCHEMA, state_key
from feedbax.web.services.project_folder import ProjectFolderService
from feedbax.web.services.project_plan import ProjectPlanService
from feedbax.contracts.project_sweep import model_field_path
from tests.support.document_train_pair import authored_documents, document_project
from tests.support.linearize import _port
from tests.support.managed_dynamics_operations import dynamics_project
from tests.support.browser_seed_actions import FileSeed, HomeSeed, NonSeed, print_action
from tests.support.saved_project import save_project
from tests.support.application_registry import application_registries


_MASS = model_field_path(ModelAddress.model_validate({
    "composites": [],
    "element": {"kind": "field", "parent": {"kind": "component", "id": "plant"}, "path": ["fields", "mass"]},
}))


def _evaluation_step(label: str):
    return {
        "kind": "evaluate",
        "label": label,
        "base": {"inline": {
            "evaluation_type": ROLLOUT_TYPE,
            "params": {
                "seed": 731,
                "trial_set": {"kind": "every_condition"},
                "trial_policy": "paired",
                "variation": [],
            },
        }},
        "inputs": {"subject": {"step": "train", "checkpoint": "last"}},
    }


def _evaluation_project():
    raw = document_project(authored_documents())
    raw["steps"]["train"]["base"]["inline"]["training_config"]["checkpoints"] = [{"every": 1}]
    baseline = _evaluation_step("Baseline")
    raw["steps"].update({
        "baseline": baseline,
        "conditions": baseline | {"label": "Conditions", "sweep": {"axes": {"mass": {"values": {
            name: {"value": mass, "patches": {"params.seed": {"value": 732}, _MASS: {"value": mass}}}
            for name, mass in (("nominal", 1), ("heavy", 2))
        }}}}},
        "unsupported": baseline | {
            "label": "Unsupported",
            "inputs": {"subject": {"step": "train", "checkpoint": {"best_by": "loss"}}},
        },
    })
    finite = deepcopy(baseline)
    finite["label"] = "Finite"
    finite["inputs"]["subject"]["checkpoint"] = {"batches": [2, 1]}
    raw["steps"]["finite"] = finite
    return raw


def _seed(home: str, project_id: str, raw: dict, presentation: dict | None = None):
    paths = AppPaths.resolve(instance_root=Path(home))
    with closing(ProjectFolderService(paths.web / "projects", application_registries())) as folders:
        project = Project.model_validate(raw)
        save_project(folders.root / project_id, project)
        if presentation is not None:
            (folders.root / project_id / "presentation.json").write_text(json.dumps(presentation) + "\n")
        return folders.open(project_id).snapshot.project_id


def seed(home: str, project_id: str):
    return _seed(home, project_id, _evaluation_project())


def seed_stated_objectives(home: str, project_id: str):
    """The evaluation project with two more Objective documents: `Score`, its effort term weighed twice, and `Unscored`,
    whose effort term measures an output the Model does not have."""
    raw = _evaluation_project()
    score = deepcopy(raw["documents"]["objective"])
    score["label"] = "Score"
    score["payload"]["terms"]["effort"]["weight"] = 2
    unscored = deepcopy(raw["documents"]["objective"])
    unscored["label"] = "Unscored"
    unscored["payload"]["terms"]["effort"]["measure"] = "sqnorm(outputs.absent)"
    raw["documents"].update({"score": score, "unscored": unscored})
    return _seed(home, project_id, raw)


def seed_analyze_objective(home: str, project_id: str):
    """The point-mass project with two Analyze steps whose linearization reads the Objective: `Trained` reads the
    Train's Model, and `Initial` reads the Model document, whose only Problem is that nothing states its Objective."""
    raw = dynamics_project()
    documents = raw["steps"]["train"]["base"]["inline"]["trial_documents"]
    objective = raw["documents"][documents["objective"]["document"]]
    objective["label"] = "Objective"
    raw["documents"]["score"] = deepcopy(objective) | {"label": "Score"}
    analysis = raw["documents"]["dynamics-analysis"]["payload"]
    analysis.pop("views")
    analysis["inputs"].pop("states")
    analysis["operations"] = {"scored": {
        "label": "Scored",
        "operation": "feedbax.linearize",
        "inputs": {"model": {"input": "model"}, "task": {"input": "task"}},
        "params": {
            "inputs": [_port("plant", "force", "input").model_dump(mode="json")],
            "outputs": ["objective"],
        },
    }}
    del raw["steps"]["rollout"]
    analyze = raw["steps"].pop("analyze")
    for name, label, model in (
        ("trained", "Trained", {"step": "train", "checkpoint": "last"}),
        ("initial", "Initial", {"kind": "initial_model", "source": documents["model"]}),
    ):
        raw["steps"][name] = analyze | {
            "label": label, "inputs": {"model": model, "task": analyze["inputs"]["task"]},
        }
    return _seed(home, project_id, raw)


def seed_analyze_progress(home: str, project_id: str):
    """The point-mass project with an Analyze step `Roots` that seeks fixed points at every saved update of an
    eight-update Train, long enough per update to be seen running."""
    raw = dynamics_project()
    config = raw["steps"]["train"]["base"]["inline"]["training_config"]
    config.update(n_batches=8, checkpoints=[{"every": 1}])
    analysis = raw["documents"]["dynamics-analysis"]["payload"]
    analysis.pop("views")
    analysis["inputs"].pop("states")
    analysis["operations"] = {"roots": analysis["operations"]["roots"] | {
        "params": {"loss_tolerance": 1e-30, "max_updates": 10_000},
    }}
    del raw["steps"]["rollout"]
    analyze = raw["steps"]["analyze"]
    analyze["label"] = "Roots"
    analyze["inputs"] = {"model": {"step": "train", "checkpoint": [{"every": 1}]}, "task": analyze["inputs"]["task"]}
    return _seed(home, project_id, raw)


def seed_eight_trials(home: str, project_id: str):
    """The evaluation project with a task of eight validation trials, which the baseline records every one of."""
    raw = _evaluation_project()
    task = raw["documents"]["task"]["payload"]
    task["validation_trials"] = dict(islice(task["validation_trials"].items(), 8))
    return _seed(home, project_id, raw)


def seed_own_trials(home: str, project_id: str):
    """The evaluation project with an Evaluate `trials` over the Train's checkpoints whose own Task, `Short task`, has the
    first two of the task's validation trials."""
    raw = _evaluation_project()
    task = deepcopy(raw["documents"]["task"])
    task["label"] = "Short task"
    task["payload"]["validation_trials"] = dict(islice(task["payload"]["validation_trials"].items(), 2))
    raw["documents"]["short-task"] = task
    baseline = raw["steps"]["baseline"]
    raw["steps"]["trials"] = baseline | {
        "label": "Trials", "sweep": {"axes": {"subject": {"input": "subject"}}},
        "base": {"inline": baseline["base"]["inline"] | {"trial_documents": {"task": {"document": "short-task"}}}},
    }
    return _seed(home, project_id, raw)


def seed_sixty_four_trials(home: str, project_id: str):
    """The evaluation project with a task of 64 validation trials, each target moved a little, which the baseline records."""
    raw = _evaluation_project()
    task = raw["documents"]["task"]["payload"]
    trials = tuple(task["validation_trials"].values())
    scaled = {}
    for index in range(64):
        cycle, row = divmod(index, len(trials))
        trial = deepcopy(trials[row])
        trial["label"] = f"Trial {index + 1}"
        target = json.loads(trial["variables"]["target"])
        trial["variables"]["target"] = json.dumps([value + 0.001 * cycle for value in target])
        trial["label"] = f"Trial {index + 1}"
        scaled[f"trial-{index + 1}"] = trial
    task["validation_trials"] = scaled
    return _seed(home, project_id, raw)


def seed_two_replicates(home: str, project_id: str):
    """The evaluation project with its Train fitting two replicates, which the baseline records together."""
    raw = _evaluation_project()
    raw["steps"]["train"]["base"]["inline"]["training_config"]["replicates"] = 2
    return _seed(home, project_id, raw)


def _mean_conditions_project():
    """The eight-trial evaluation project with its last four trials catch trials, so that By has two conditions."""
    raw = _evaluation_project()
    task = raw["documents"]["task"]["payload"]
    task["validation_trials"] = dict(islice(task["validation_trials"].items(), 8))
    for trial in islice(task["validation_trials"].values(), 4, None):
        trial["variables"]["catch"] = True
    return raw


def seed_mean_conditions(home: str, project_id: str):
    return _seed(home, project_id, _mean_conditions_project())


def seed_mean_figure(home: str, project_id: str):
    """The two-condition project with an Analyze of the baseline that draws Speed by trial."""
    return _seed(home, project_id, _mean_figure_project())


def seed_swept_mean_figure(home: str, project_id: str):
    """The Speed by trial Analyze of each of two Trains, which differ in their batch size."""
    raw = _mean_figure_project()
    raw["steps"]["train"]["sweep"] = {"axes": {"batch": {"values": {
        name: {"value": size, "patches": {"training_config.batch_size": {"value": size}}}
        for name, size in (("small", 2), ("large", 4))
    }}}}
    raw["steps"]["baseline"]["sweep"] = {"axes": {"trained": {"input": "subject"}}}
    raw["steps"]["analyze"]["sweep"] = {"axes": {"trained": {"input": "states"}}}
    for step in ("conditions", "unsupported", "finite"):
        del raw["steps"][step]
    return _seed(home, project_id, raw)


def seed_not_kept_mean_figure(home: str, project_id: str):
    """The Speed by trial Analyze over a baseline that keeps only its Task's fields and the positions its Scene draws,
    so the velocity the figure's Mean reads is not kept."""
    raw = _mean_figure_project()
    raw["steps"]["baseline"] |= {"keep": False, "keep_outputs": {
        "/v1/task/": True, "/v1/model/state/plant/effector~1position": True,
    }}
    return _seed(home, project_id, raw)


def seed_selected_figure(home: str, project_id: str):
    """The Speed by trial Analyze reading the first four trials of the baseline through a Select."""
    raw = _mean_figure_project()
    analysis = raw["documents"]["analysis"]["payload"]
    analysis["operations"] = {"select": {
        "label": "Select",
        "operation": "feedbax.select",
        "params": {"dimension": "trial", "selection": {"kind": "position", "to": 4}},
        "inputs": {"dataset": {"input": "states"}},
    }} | analysis["operations"]
    analysis["operations"]["speed"]["inputs"] = {"states": {"element": "select", "product": "dataset"}}
    return _seed(home, project_id, raw)


def seed_long_list(home: str, project_id: str):
    """The Speed by trial Analyze with a Select of the last two of a hundred trials, a list its catalog does not state whole."""
    raw = _mean_figure_project()
    task = raw["documents"]["task"]["payload"]
    trial = next(iter(task["validation_trials"].values()))
    task["validation_trials"] = {f"reach-{number}": trial | {"label": f"Reach {number}"} for number in range(100)}
    analysis = raw["documents"]["analysis"]["payload"]
    analysis["operations"]["select"] = {
        "label": "Select",
        "operation": "feedbax.select",
        "params": {"dimension": "trial", "selection": {
            "kind": "values", "coordinate": "trial", "values": ["reach-98", "reach-99"],
        }},
        "inputs": {"dataset": {"input": "states"}},
    }
    return _seed(home, project_id, raw)


def _mean_figure_project():
    raw = _mean_conditions_project()
    raw["documents"]["analysis"] = {"schema": ANALYSIS_SCHEMA, "label": "Analysis", "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"speed": {
            "label": "Speed",
            "operation": "feedbax.trial_speed",
            "params": {"velocity": "/v1/model/state/plant/effector~1velocity"},
            "inputs": {"states": {"input": "states"}},
        }},
        "views": {"by_trial": {
            "label": "By trial",
            "figure": {"template": "feedbax.SpeedByTrial"},
            "inputs": {"speed": {"element": "speed", "product": "speed"}},
        }},
    }}
    raw["steps"]["analyze"] = {
        "kind": "analyze", "label": "Analyze", "base": {"document": "analysis"},
        "inputs": {"states": {"step": "baseline"}},
    }
    return raw


def seed_member_figure(home: str, project_id: str):
    """An Analyze that stacks two Evaluates, labelled apart from their keys, and draws their positions in one layer."""
    raw = _mean_conditions_project()
    raw["steps"] = {
        "train": raw["steps"]["train"],
        "first": _evaluation_step("Quiet room"),
        "second": _evaluation_step("Loud room"),
        "analyze": {
            "kind": "analyze", "label": "Analyze", "base": {"document": "analysis"},
            "inputs": {"states": [{"step": "first"}, {"step": "second"}]},
        },
    }
    raw["documents"]["analysis"] = {"schema": ANALYSIS_SCHEMA, "label": "Analysis", "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "views": {"positions": {
            "label": "Positions",
            "inputs": {"trials": {"input": "states"}},
            "figure": {
                "data": ["trials"],
                "layout": {"hand": {"row": 1, "col": 1}},
                "layers": {"line": {
                    "role": "trials", "panel": "hand", "mark": "line",
                    "group": ["member", "trial"], "select": {"checkpoint": {"index": 0}},
                    "encode": {"x": "state_time", "y": {
                        "variable": "/v1/model/state/plant/effector~1position", "select": {"xy": "x"},
                    }},
                    "style": {"label": "Position"},
                }},
            },
        }},
    }}
    return _seed(home, project_id, raw)


def seed_step_rename(home: str, project_id: str):
    """Train, an Evaluate reading it, a Train-scoped project sweep target, a group and an arranged sweep order."""
    raw = _evaluation_project()
    raw["steps"] = {name: raw["steps"][name] for name in ("train", "baseline")}
    raw["steps"]["train"]["group"] = ["fitting"]
    raw["sweep"] = {"axes": {"batch": {"values": {
        "small": {"value": 4, "patches": {"steps.train.base.inline.training_config.batch_size": {"value": 4}}},
    }}}}
    return _seed(home, project_id, raw, {"steps": {"train": {"sweep_order": ["batch"]}}})


def seed_nested_groups(home: str, project_id: str):
    """Train in `Study`, two Evaluates in `Study / Test bank`, which is collapsed, and one in `Other`."""
    raw = _evaluation_project()
    del raw["steps"]["unsupported"]
    raw["steps"]["train"]["group"] = ["Study"]
    for name in ("baseline", "conditions"):
        raw["steps"][name]["group"] = ["Study", "Test bank"]
    raw["steps"]["finite"]["group"] = ["Other"]
    return _seed(home, project_id, raw, {"groups": [{"name": "Study", "groups": [{"name": "Test bank", "collapsed": True}]}]})


def seed_step_names(home: str, project_id: str):
    """Two Train steps labelled `Train`, in `Fast` and in `Slow`, and `Baseline`, ungrouped, reading the one in `Slow`."""
    raw = _evaluation_project()
    raw["steps"] = {name: raw["steps"][name] for name in ("train", "baseline")}
    raw["steps"]["train"] |= {"label": "Train", "group": ["Fast"]}
    raw["steps"]["slow_train"] = deepcopy(raw["steps"]["train"]) | {"group": ["Slow"]}
    raw["steps"]["baseline"]["inputs"]["subject"]["step"] = "slow_train"
    return _seed(home, project_id, raw)


def walkthrough_files(batches: str | None = None):
    project = document_project(authored_documents())
    if batches is not None:
        train = project["steps"]["train"]["base"]["inline"]
        train["training_config"]["n_batches"] = int(batches)
    documents = [
        {"kind": "document", "id": name, "document": document}
        for name, document in project["documents"].items()
    ]
    return [*documents, {"kind": "step", "id": "train", "step": project["steps"]["train"]}]


def series_files():
    files = walkthrough_files("4")
    files[-1]["step"]["base"]["inline"]["training_config"]["checkpoints"] = [{"every": 2}]
    return files


def missing_run_files():
    """A Train over seeds 0 to 3 and an Evaluate whose stored Runs rule asks for seed 7."""
    files = walkthrough_files()
    train = files[-1]["step"]
    train["base"]["inline"]["seed"] = 0
    train["sweep"] = {"axes": {"seed": {"path": "seed", "values": [0, 1, 2, 3]}}}
    evaluate = _evaluation_step("Evaluate")
    evaluate["inputs"]["subject"]["where"] = {"rule": "seed=7"}
    evaluate["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    return [*files, {"kind": "step", "id": "evaluate", "step": evaluate}]


def measured_subset_files():
    files = walkthrough_files()
    files[-1]["step"]["sweep"] = {"axes": {"updates": {"values": {
        name: {"label": name, "patches": {
            "training_config.n_batches": {"value": updates},
        }}
        for name, updates in (("Long", 4), ("Medium", 3), ("Short", 2))
    }}}}
    return files


def grouped_subset_files():
    files = measured_subset_files()
    train = files[-1]["step"]
    del train["sweep"]["axes"]["updates"]["values"]["Medium"]
    train["base"]["inline"]["seed"] = 0
    train["sweep"]["axes"]["replicate"] = {"values": {
        name: {"label": label, "patches": {"seed": {"value": seed}}}
        for name, label, seed in (("zeta", "First", 1), ("alpha", "Second", 2))
    }}
    return files


def task_pivot_files():
    files = walkthrough_files()
    train = files[-1]["step"]
    train["base"]["inline"]["seed"] = 0
    train["sweep"] = {"axes": {
        "learning-rate": {"values": {
            name: {"label": name, "value": rate, "patches": {
                "settings.optimizer.learning_rate.value": {"value": rate},
            }} for name, rate in (("Slow", 0.001), ("Medium", 0.002), ("Fast", 0.003))
        }},
        "seed": {"values": {
            name: {"label": name, "value": seed, "patches": {"seed": {"value": seed}}}
            for name, seed in (("one", 1), ("two", 2))
        }},
    }}
    task = next(file["document"] for file in files if file["id"] == "task")
    documents = []
    for name, label, count in (("short-task", "Short task", 2), ("long-task", "Long task", 3)):
        document = deepcopy(task)
        document["label"] = label
        document["payload"]["id"] = name
        trials = document["payload"]["validation_trials"]
        document["payload"]["validation_trials"] = dict(islice(trials.items(), count))
        documents.append({"kind": "document", "id": name, "document": document})
    evaluate = _evaluation_step("Evaluate")
    evaluate["base"]["inline"]["params"]["variation"] = {"task": {
        "op": "replace", "path": "task", "value": {"document": "short-task"},
    }}
    evaluate["inputs"]["subject"]["where"] = {"rule": "learning-rate=Slow,Fast seed=one"}
    evaluate["sweep"] = {"axes": {
        "subject": {"input": "subject"},
        "task": {"label": "Task", "values": {
            name: {"label": label, "patches": {"params.variation.task.value": {"value": {"document": name}}}}
            for name, label in (("short-task", "Short Task"), ("long-task", "Long Task"))
        }},
    }}
    return [*files, *documents, {"kind": "step", "id": "evaluate", "step": evaluate}]


def scoped_series_files():
    evaluation = _evaluation_step("Evaluate")
    evaluation["inputs"]["subject"]["checkpoint"] = [{"every": 2}]
    evaluation["sweep"] = {"axes": {
        "subject": {"input": "subject"},
        "replicate": {"values": {
            "left": {"label": "Left", "patches": {"params.seed": {"value": 31}}},
            "right": {"label": "Right", "patches": {"params.seed": {"value": 32}}},
        }},
    }}
    return [*series_files(), {"kind": "step", "id": "evaluate", "step": evaluation}]


def seed_series_variants(home: str):
    *documents, train = series_files()
    evaluation = _evaluation_step("Evaluate")
    evaluation["sweep"] = {"axes": {"subject": {"input": "subject"}}}
    project = Project.model_validate({
        "documents": {file["id"]: file["document"] for file in documents},
        "steps": {"train": train["step"], "evaluate": evaluation},
        "sweep": {"rows": {"base": {"label": "Baseline"}, "comparison": {"from": "base", "label": "Comparison"}}},
    })
    project_id = "series-variants"
    root = AppPaths.resolve(instance_root=Path(home)).web / "projects" / project_id
    save_project(root, project, name=project_id)
    return ProjectFolderService(root.parent, application_registries()).open(project_id).snapshot.project_id


def train_measures(home: str, project: str, metric: str, *attempts: str):
    paths = AppPaths.resolve(instance_root=Path(home))
    host = HostClient(paths.host, interpreter=None)
    store = ProjectFolderService(paths.web / "projects", application_registries()).read_plan(project, revision=None).store_path
    jobs = {job["id"]: job for job in host.jobs_snapshot(project=project, start_host=False)["jobs"]}
    values = {}
    for attempt in attempts:
        completion = jobs[attempt]["outcome"]["completion"]
        verify_bound_training_completion(store, completion)
        manifest = load_manifest(canonical_manifest_path(
            "TrainingRunManifest", completion["receipt"]["manifest_id"],
            root=store,
        ))
        values[attempt] = manifest.summary_metrics[metric]
    return values


def observe(home: str, project: str, revision: str, trial_index: str):
    paths = AppPaths.resolve(instance_root=Path(home))
    folders = ProjectFolderService(paths.web / "projects", application_registries())
    jobs = JobService(HostClient(paths.host, interpreter=None), new_application_registry_bundle())
    view = ProjectPlanService(folders, jobs).read(project, revision=revision)
    variable = state_key("plant", "effector/position")
    trial = int(trial_index)
    reads = []
    original = ArrayContainerReader.read_tensor

    def read_tensor(reader, name):
        reads.append(name)
        return original(reader, name)

    from feedbax.contracts.semantic_values import model_state_address

    observed = {}
    for key, row in view.evaluations.items():
        if row.result is None:
            continue
        detail = view.evaluations.detail(key).result
        result = jobs.read_evaluation_result(
            store=view.settled.store_path, job_id=row.result.job_id,
        )
        assert result.receipt == row.result.receipt
        with result.open(result.outputs, verify=True) as dataset:
            coordinates = dataset.data("checkpoint").tolist()
            descriptor = dataset.descriptor
            assert descriptor.schema_id == STATES_SCHEMA
            assert descriptor.dimensions["state_time"] == 81
            assert descriptor.dimensions["checkpoint"] == len(coordinates)
            trials = list(view.settled.plan.row(key).evaluation_trials)
            assert dataset.data("trial").tolist() == trials
            assert len(trials) == 28
            label = trials[trial]
            assert np.isfinite(dataset.data("objective/total")).all()
            assert np.all(dataset.data("objective/coverage/effort") == 28)
            reads.clear()
            with patch.object(ArrayContainerReader, "read_tensor", read_tensor):
                if detail.checkpoint_sources:
                    samples = [
                        dataset.select(variable, labels={"checkpoint": coordinate, "trial": label})[0].tolist()
                        for coordinate in coordinates
                    ]
                    expected_reads = ["checkpoint", variable] * len(coordinates)
                else:
                    samples = [dataset.select(variable, labels={"trial": label})[0, 0].tolist()]
                    expected_reads = [variable]
        assert reads == expected_reads, reads
        facts = {
            "key": [key.variant, key.step, key.row],
            "request_id": row.request_id,
            "receipt": result.receipt.model_dump(mode="json"),
            "trial_index": trial,
            "tensor_reads": [name for name in reads if name != "checkpoint"],
            "position_address": model_state_address(variable).to_text(),
        }
        if detail.checkpoint_sources:
            facts["checkpoint_coordinate_reads"] = reads.count("checkpoint")
            facts["checkpoint_sources"] = [
                source.model_dump(mode="json") for source in detail.checkpoint_sources
            ]
            facts["checkpoints"] = [
                {"coordinate": coordinate, "samples": selected}
                for coordinate, selected in zip(coordinates, samples, strict=True)
            ]
        else:
            assert detail.checkpoint_source is not None
            facts["checkpoint_source"] = detail.checkpoint_source.model_dump(mode="json")
            facts["samples"] = samples[0]
        observed[row.result.job_id] = facts
    return observed


ACTIONS = {
    "seed": HomeSeed(seed),
    "seed-analyze-objective": HomeSeed(seed_analyze_objective),
    "seed-analyze-progress": HomeSeed(seed_analyze_progress),
    "seed-eight-trials": HomeSeed(seed_eight_trials),
    "seed-stated-objectives": HomeSeed(seed_stated_objectives),
    "seed-own-trials": HomeSeed(seed_own_trials),
    "seed-sixty-four-trials": HomeSeed(seed_sixty_four_trials),
    "seed-two-replicates": HomeSeed(seed_two_replicates),
    "seed-mean-conditions": HomeSeed(seed_mean_conditions),
    "seed-mean-figure": HomeSeed(seed_mean_figure),
    "seed-swept-mean-figure": HomeSeed(seed_swept_mean_figure),
    "seed-selected-figure": HomeSeed(seed_selected_figure),
    "seed-long-list": HomeSeed(seed_long_list),
    "seed-not-kept-mean-figure": HomeSeed(seed_not_kept_mean_figure),
    "seed-member-figure": HomeSeed(seed_member_figure),
    "seed-step-rename": HomeSeed(seed_step_rename),
    "seed-nested-groups": HomeSeed(seed_nested_groups),
    "seed-step-names": HomeSeed(seed_step_names),
    "observe": NonSeed(observe, "reads evaluated trial results from the Host"),
    "walkthrough-files": FileSeed(walkthrough_files, cases=((), ("2",))),
    "series-files": FileSeed(series_files),
    "seed-series-variants": HomeSeed(seed_series_variants, fixed_project="series-variants"),
    "scoped-series-files": FileSeed(scoped_series_files),
    "measured-subset-files": FileSeed(measured_subset_files),
    "grouped-subset-files": FileSeed(grouped_subset_files),
    "train-measures": NonSeed(train_measures, "reads retained training metrics"),
    "task-pivot-files": FileSeed(task_pivot_files),
    "missing-run-files": FileSeed(missing_run_files),
}


if __name__ == "__main__":
    print_action(ACTIONS)
