from feedbax.contracts.project import Step
from feedbax.web.services.project_plan import step_editors


def _evaluate(params: dict, **fields) -> Step:
    return Step.model_validate({
        "kind": "evaluate", "label": "Check",
        "base": {"inline": {"evaluation_type": "feedbax.rollout", "params": params}}, **fields,
    })


# Catches a Loaded Model Evaluate with no subject sweep, such as a Hold check, drawn without its Trials field.
def test_a_loaded_model_evaluate_has_trials_and_no_subject_runs():
    step = _evaluate(
        {"seed": 0, "trial_set": {"kind": "conditions", "ids": ["hold"]}, "variation": [{"path": "task.x", "value": 1}]},
        inputs={"subject": {"kind": "loaded_model", "source": {"document": "weights"}}},
    )
    assert step_editors(step) == ["objective", "trials"]


# Catches an Evaluate whose stored form omits its default variation losing its Runs and Trials editors.
def test_a_swept_step_subject_evaluate_has_both_editors():
    step = _evaluate(
        {"seed": 731, "trial_set": {"kind": "every_condition"}},
        sweep={"axes": {"subject": {"input": "subject"}}},
        inputs={"subject": {"step": "train", "where": {"rule": "seed=7"}, "checkpoint": "last"}},
    )
    assert step_editors(step) == ["objective", "trials", "subject_runs"]


# Catches a Trials field drawn over a step whose stored trials it would not change.
def test_an_evaluate_with_stored_trials_has_no_trials_editor():
    step = _evaluate({"trials": ["a"]}, inputs={"subject": {"kind": "loaded_model", "source": {"document": "weights"}}})
    assert step_editors(step) == ["objective"]
