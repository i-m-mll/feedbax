"""What a rollout Evaluate request must hold to run: the checks the compiler states as a row's Problem and admission
and the workers apply to the request they decode."""

from collections.abc import Callable, Mapping, Sequence
from functools import partial

from pydantic import JsonValue, ValidationError

from feedbax.checkpoint_coordinates import finite_coordinates
from feedbax.contracts.base import validation_failures
from feedbax.contracts.identity import read_payload
from feedbax.contracts.loaded_model import IMPORTED_MODEL_MEDIA_TYPE
from feedbax.contracts.model_input import INITIAL_MODEL_MEDIA_TYPE, OBJECTIVE_INPUT_MEDIA_TYPE, TASK_INPUT_MEDIA_TYPE
from feedbax.contracts.project_sources import pointer
from feedbax.contracts.request_refs import (
    BatchMember, BatchSetMember, BestRank, ContentRef, InputMember, LastMember, ProductRef, UpdateSeriesMember,
    is_synthesized_model_product,
)
from feedbax.contracts.request_specs import EvaluationRequestSpec
from feedbax.contracts.rollout import ROLLOUT_TYPE, CannotRun, RolloutParameters, authored_variation

type EvaluationSubject = ProductRef | BestRank | ContentRef


def evaluation_checkpoint_coordinates(subject: EvaluationSubject) -> tuple[int, ...] | None:
    if not isinstance(subject, ProductRef):
        return None
    if isinstance(subject.select, BatchMember):
        return finite_coordinates((subject.select.batch,))
    if isinstance(subject.select, UpdateSeriesMember):
        return subject.select.updates
    if isinstance(subject.select, BatchSetMember):
        return subject.select.batches
    return None


def check_rollout_request(
    spec: EvaluationRequestSpec, inputs: Mapping[str, Sequence[InputMember]], *,
    read: Callable[[JsonValue], RolloutParameters] = partial(read_payload, RolloutParameters),
) -> tuple[RolloutParameters, EvaluationSubject]:
    """The parameters and subject of a rollout of ``spec`` reading ``inputs``, or ``CannotRun`` with why it cannot run.
    The compiler states it as the row's Problem; admission and the workers apply it to the request they decode."""
    if spec.evaluation_type != ROLLOUT_TYPE:
        raise CannotRun("/evaluation_type", "requires the built-in rollout evaluation")
    if spec.numerical_settings.model_dump(exclude_none=True):
        raise CannotRun("/numerical_settings", "numerical overrides are unavailable")
    members = inputs.get("subject", ())
    if len(members) != 1:
        raise CannotRun("/inputs/subject", "requires one Model subject")
    subject = members[0].reference
    if isinstance(subject, ContentRef):
        initial_evaluation_references(inputs)
    elif inputs.keys() - {"subject", "objective"}:
        raise CannotRun("/inputs", "a model product rollout takes its subject and an optional Objective")
    elif not is_synthesized_model_product(subject) and not isinstance(subject, BestRank) and (
        not isinstance(subject, ProductRef)
        or subject.role != "checkpoint"
        or not subject.request_id.startswith("train:")
        or not isinstance(subject.select, (LastMember, BatchMember, BatchSetMember, UpdateSeriesMember))
    ):
        raise CannotRun(
            "/inputs/subject/checkpoint",
            "requires a Train checkpoint selected by last, an exact batch, a batch set, or an update series",
        )
    evaluation_objective_reference(inputs)
    try:
        evaluation_checkpoint_coordinates(subject)
    except ValueError as error:
        raise CannotRun("/inputs/subject/checkpoint", str(error)) from error
    try:
        params = read(spec.params)
    except ValidationError as error:
        failure = validation_failures(error, "params")[0]
        path = pointer(tuple(map(str, failure.loc)))
        raise CannotRun(path, failure.message) from error
    if params.best_variant_tasks and (
        not isinstance(subject, BestRank)
        or params.best_variant_tasks.keys() - {candidate.request_id for candidate in subject.candidates}
    ):
        raise CannotRun("/params/best_variant_tasks", "Task variants must name candidates of the ranked subject")
    for path, patch in authored_variation(params.variation):
        if "op" not in patch.model_fields_set:
            raise CannotRun(f"{path}/op", "declare the override operation explicitly")
    return params, subject


def initial_evaluation_references(inputs: Mapping[str, Sequence[InputMember]]) -> dict[str, ContentRef]:
    required = {
        "subject": {INITIAL_MODEL_MEDIA_TYPE, IMPORTED_MODEL_MEDIA_TYPE},
        "task": {TASK_INPUT_MEDIA_TYPE},
    }
    if "objective" in inputs:
        required["objective"] = {OBJECTIVE_INPUT_MEDIA_TYPE}
    if inputs.keys() != required.keys():
        raise CannotRun("/inputs", "initial Evaluate requires a Model and Task, with an optional Objective")
    return {role: _evaluation_document_reference(inputs, role, media_types) for role, media_types in required.items()}


def _evaluation_document_reference(
    inputs: Mapping[str, Sequence[InputMember]], role: str, media_types: set[str],
) -> ContentRef:
    members = inputs[role]
    if len(members) == 1 and isinstance(content := members[0].reference, ContentRef):
        if not content.tree and content.media_type in media_types:
            return content
    raise CannotRun(f"/inputs/{role}", "requires one immutable document of the declared kind")


def evaluation_objective_reference(inputs: Mapping[str, Sequence[InputMember]]) -> ContentRef | None:
    if "objective" in inputs:
        return _evaluation_document_reference(inputs, "objective", {OBJECTIVE_INPUT_MEDIA_TYPE})
    return None
