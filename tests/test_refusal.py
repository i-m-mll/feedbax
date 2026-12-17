"""Refusals: declared codes, and validation failures read as refusals at their places."""

from typing import Literal

import pytest
from pydantic import BaseModel, Field, JsonValue, ValidationError

from feedbax.contracts.refusal import (
    Place, Refusal, TextTooLong, ValueBelowMinimum, ValueMissing, ValueNotOneOf, invalid_values,
)


def test_a_text_that_names_no_parameter_fails_at_declaration() -> None:
    """Caught: a code whose text has a slot no parameter fills, which the page and ``feedbax`` could not print."""
    with pytest.raises(TypeError, match="limit"):
        class _Unfilled(Refusal, code="test_unfilled", text="Must be under {limit}."):
            bound: int


def test_a_parameter_of_plain_text_fails_at_declaration() -> None:
    """Caught: a parameter that carries a sentence, which would reach the reader unconverted."""
    with pytest.raises(TypeError, match="reason"):
        class _Sentence(Refusal, code="test_sentence", text="Refused: {reason}"):
            reason: str


class _Settings(BaseModel):
    rate: float = Field(ge=0)
    mode: Literal["fast", "slow"]
    label: str = Field(max_length=4)
    seed: int


def test_validation_failures_are_refusals_at_their_places() -> None:
    """Caught: a failure read with the wrong code or bound, or placed outside the document that held the value."""
    with pytest.raises(ValidationError) as caught:
        _Settings.model_validate({"rate": -1, "mode": "medium", "label": "too long"})
    at = Place(step="train", row="r0", file="steps/train.json", pointer="/settings")
    refusals = invalid_values(caught.value, at)

    assert refusals == (
        ValueBelowMinimum(minimum=0, at=at.model_copy(update={"pointer": "/settings/rate"})),
        ValueNotOneOf(choices=("fast", "slow"), at=at.model_copy(update={"pointer": "/settings/mode"})),
        TextTooLong(maximum=4, at=at.model_copy(update={"pointer": "/settings/label"})),
        ValueMissing(at=at.model_copy(update={"pointer": "/settings/seed"})),
    )
    assert all(refusal.line().startswith("train@r0 steps/train.json/settings/") for refusal in refusals)


SERVER_TEXT_CODES = frozenset({
    "admission_rejected", "ambiguous_run", "authored_graph_variation", "bad_external_content", "bad_pointer",
    "bad_reference", "blocked_input", "cannot_resume", "cannot_run", "checkpoint_misfit", "command_failed",
    "document_cycle", "expression_arity", "expression_cycle", "expression_duplicate_name", "expression_length_budget",
    "expression_level_too_fine", "expression_list_count", "expression_missing_limit", "expression_out_of_scope",
    "expression_parse", "expression_plugin_missing", "expression_structure", "expression_type_mismatch",
    "expression_unbounded_length", "expression_unit_mismatch", "expression_unknown_function", "expression_unknown_name",
    "invalid_arguments", "invalid_delta", "invalid_document", "invalid_payload",
    "invalid_project_input", "invalid_sweep", "job_conflict", "missing_authority", "missing_document",
    "missing_package", "missing_step", "model_edit_refused", "model_owner_unsupported", "models_differ",
    "not_an_operation",
    "package_unavailable", "packages_unloadable", "project_invalid", "read_by_heavy_step", "release_refused",
    "retirement_refused", "rule_refused", "service_failed", "set_field_invalid", "side_run_is_a_row", "side_run_kind",
    "side_run_live", "side_run_path", "step_changed", "step_cycle", "store_check_refused", "store_refused",
    "studio_not_running", "studio_unreachable", "unbound_required", "undeclared_metric",
    "unknown_address", "unknown_result", "unknown_row", "unknown_run", "unknown_schema", "unknown_selector",
    "unknown_side_run", "unsupported_plan",
    "help_edit_refused", "replay_refused", "session_refused",
    "admission_changed", "checkpoint_unreadable", "collected_attempt_unreadable", "host_database_unconvertible",
    "runtime_unavailable", "store_unreadable",
    "failed_before_conversion", "operation_parameters_invalid", "omitted_dataset_field", "run_not_confirmed",
    "invalid_request", "preparation_failed", "compilation_failed", "incompatible_checkpoint",
})
"""The codes whose text is still a sentence the server wrote. A code leaves this list when its sentence becomes
parameters; no code joins it except one that passes on another record's sentence by the plan (a machine session's, a help edit's, a replay's, and the Host's Store reads), and a job's failure that carried its sentence before failures were declared (the stored ones, and the sentences of a Train's and an Analyze's raise sites)."""


def test_no_new_code_states_its_problem_in_server_text() -> None:
    import feedbax.contracts.jobs  # noqa: F401 -- declares the refusals its records carry
    import feedbax.contracts.project_resolution  # noqa: F401
    from feedbax.contracts.refusal import declared_refusals

    server = {code for code, record in declared_refusals().items() if "server" in record.slots.values()}
    assert server <= SERVER_TEXT_CODES, sorted(server - SERVER_TEXT_CODES)
    assert SERVER_TEXT_CODES <= declared_refusals().keys(), sorted(SERVER_TEXT_CODES - declared_refusals().keys())


def test_a_train_states_its_own_sentence_and_not_a_librarys() -> None:
    """Caught: a library's plain `ValueError` (NumPy's, JAX's, Equinox's) recorded as a Train's refusal, its sentence
    shown in Activity; and Feedbax's own check in the building phase recorded as a defect."""
    import numpy as np

    from feedbax.contracts.analysis_document import _analysis_role
    from feedbax.host.training_worker import _error

    with pytest.raises(ValueError) as library:
        np.linspace(0, 1, -1)
    assert _error(library.value, "building").keys() == {"defect"}

    with pytest.raises(ValueError) as own:
        _analysis_role("objective")
    assert _error(own.value, "building")["code"] == "preparation_failed"


def test_every_module_that_declares_a_code_is_listed() -> None:
    """Caught: a refusal declared in a module the registry does not import, whose code a fresh process would then
    treat as undeclared."""
    import ast
    from pathlib import Path

    import feedbax
    from feedbax.contracts.refusal import DECLARING_MODULES

    root = Path(feedbax.__file__).parent
    declaring = {
        ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for path in root.rglob("*.py")
        if any(
            isinstance(node, ast.ClassDef) and any(keyword.arg == "code" for keyword in node.keywords)
            for node in ast.walk(ast.parse(path.read_text()))
        )
    } - {"feedbax.contracts.refusal"}
    assert declaring == set(DECLARING_MODULES), sorted(declaring ^ set(DECLARING_MODULES))


@pytest.mark.real_process("a fresh interpreter that imports only the registry must answer with every declared code")
def test_a_fresh_process_declares_every_code() -> None:
    """Caught: ``declared_refusals`` answering from the modules a process happened to import."""
    import json
    import subprocess
    import sys

    from feedbax.contracts.refusal import declared_refusals

    program = (
        "import json; from feedbax.contracts.refusal import declared_refusals; "
        "print(json.dumps(sorted(declared_refusals())))"
    )
    fresh = subprocess.run([sys.executable, "-c", program], check=True, capture_output=True, text=True)
    assert json.loads(fresh.stdout) == sorted(declared_refusals())


def _values(annotation: object) -> list:
    """Values of ``annotation``, one per member of each union it holds, built without validation so a pattern a field
    states does not matter: a refusal's hash reads only what its records hold."""
    import itertools
    import types
    import typing
    from collections.abc import Mapping

    origin, arguments = typing.get_origin(annotation), typing.get_args(annotation)
    if isinstance(annotation, typing.TypeAliasType):
        return _values(annotation.__value__)
    if origin is typing.Annotated:
        return _values(arguments[0])
    if origin in (typing.Union, types.UnionType):
        return [value for member in arguments if member is not type(None) for value in _values(member)]
    if origin is typing.Literal:
        return [arguments[0]]
    if origin is tuple:
        return [(value,) for value in _values(arguments[0])]
    if origin is frozenset:
        return [frozenset([value]) for value in _values(arguments[0])]
    if origin in (dict, Mapping):
        return [{"key": value} for value in _values(arguments[1])]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        fields = {name: _values(field.annotation) for name, field in annotation.model_fields.items() if name != "code"}
        return [
            annotation.model_construct(**dict(zip(fields, combination)))
            for combination in itertools.product(*fields.values())
        ]
    for kind, value in ((bool, True), (int, 1), (float, 1.0), (str, "x"), (bytes, b"x"), (object, "x")):
        if annotation is kind:
            return [value]
    if annotation is JsonValue:
        return ["x"]
    raise NotImplementedError(f"No example value for {annotation!r}.")


def test_every_declared_refusal_hashes_with_each_place_it_can_hold() -> None:
    """Caught: ``feedbax run`` raising ``TypeError`` printing a rejected row, because the refusal at an Analyze place
    could not be a dict key."""
    from feedbax.contracts.refusal import declared_refusals

    for code, record in declared_refusals().items():
        for refusal in _values(record):
            assert isinstance(hash(refusal), int), code
