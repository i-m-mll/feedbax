"""Typed request parameters. Inputs and attempt policy live outside these models."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, JsonValue, ValidatorFunctionWrapHandler, WrapValidator, field_validator,
    model_validator,
)

from feedbax._frozen_json import FrozenArray, FrozenObject
from feedbax.contracts.figure_document import FigureDocument
from feedbax.contracts.identity import freeze_json
from feedbax.contracts.model_address import ModelAddress
from feedbax.contracts.report_document import ReportDocument
from feedbax.contracts.request_refs import Name, UpdateCadence, UpdateCheckpoint, UpdateRule, first_update, update_coordinates
from feedbax.contracts.request_identity_guard import IdentityUntaggedFamily
from feedbax.contracts.studio_figure import FigureNames
from feedbax.contracts.table_document import TableDocument
from feedbax.contracts.training import TrialDocuments as TrialDocuments
from feedbax.plugins.declarations import validate_declaration_key


def _shared_json(value: object, validate: ValidatorFunctionWrapHandler) -> JsonValue:
    # A read-only object or array was JSON when it was made, and cannot have changed.
    return value if type(value) in (FrozenObject, FrozenArray) else freeze_json(validate(value))


SharedSettings = Annotated[dict[str, Annotated[JsonValue, WrapValidator(_shared_json)]], AfterValidator(freeze_json)]
"""A request's settings or parameters, read-only: a spec is shared by every reader, and a change builds a new spec."""


class NumericalSettings(BaseModel):
    """Runtime settings that change the computation."""

    model_config = ConfigDict(extra="forbid")
    floating_point_bits: Literal[32, 64] | None = None
    matmul_precision: (
        Literal["default", "high", "highest", "bfloat16", "tensorfloat32", "float32"] | None
    ) = None
    deterministic: bool | None = Field(default=None, strict=True)


class RequestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    numerical_settings: NumericalSettings = Field(default_factory=NumericalSettings)


class DocumentTrainingConfig(BaseModel):
    """Run controls authored alongside a Model, Task and Objective."""

    model_config = ConfigDict(extra="forbid")

    n_batches: int = Field(default=2000, gt=0, lt=2**31, title="Batches")
    batch_size: int = Field(default=128, gt=0)
    checkpoints: Annotated[UpdateRule, IdentityUntaggedFamily(UpdateCheckpoint)] = Field(
        default=(UpdateCadence(every=100),), title="Checkpoints",
    )
    """The updates a run saves, besides its last and those its readers demand."""
    replicates: int = Field(default=1, gt=0)


def saved_updates(
    rule: UpdateRule, *, origin: int, target: int, demanded: Iterable[int] = (),
) -> tuple[int, ...]:
    """The updates a run from ``origin`` to ``target`` saves, in order: a fresh run's starting state, those its rule
    states, those ``demanded`` within the run, and its last."""
    first = first_update(origin)
    starting = () if origin else (origin,)
    stated = update_coordinates(rule, first=first, horizon=target)
    return tuple(sorted({*starting, *stated, *(update for update in demanded if first <= update < target), target}))


class TrainContinuation(BaseModel):
    """Continue the completed-update clock while selecting which runtime state to carry."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["continue_from"] = "continue_from"
    source_completed_updates: int = Field(gt=0, lt=2**31)
    state: Literal["preserve", "reset"]
    rng: Literal["carry", "reset"]
    schedule: Literal["continue", "restart"]


class DocumentTrainingRequestSpec(RequestSpec):
    """Managed Train parameters with method settings separate from run controls."""

    trial_documents: TrialDocuments
    method: str
    settings: SharedSettings
    training_config: DocumentTrainingConfig
    seed: int | None = Field(default=None, strict=True, ge=0, lt=2**32)
    checkpoint_initialization: Literal["initialize_from"] | TrainContinuation | None = None

    @field_validator("method")
    @classmethod
    def _method_key(cls, key: str) -> str:
        return validate_declaration_key(key)

    @property
    def continuation(self) -> TrainContinuation | None:
        policy = self.checkpoint_initialization
        return policy if isinstance(policy, TrainContinuation) else None

    @property
    def target_total(self) -> int:
        return self.origin + self.training_config.n_batches

    @property
    def origin(self) -> int:
        """The completed-update count the run starts from."""
        return self.continuation.source_completed_updates if self.continuation else 0

    def saved_updates(self, demanded: Iterable[int] = ()) -> tuple[int, ...]:
        return saved_updates(
            self.training_config.checkpoints, origin=self.origin, target=self.target_total, demanded=demanded,
        )

    @model_validator(mode="after")
    def _supported_run_controls(self) -> DocumentTrainingRequestSpec:
        if self.target_total >= 2**31:
            raise ValueError("The completed-update clock exceeds its supported range.")
        if self.numerical_settings.model_dump(exclude_none=True):
            raise ValueError("Train does not support overriding numerical settings.")
        return self


class SynthesisRequestSpec(RequestSpec):
    """A method run on the resolved Model, Task and Objective under one target."""

    trial_documents: TrialDocuments
    method: str
    settings: SharedSettings
    target: ModelAddress = ModelAddress.at_stored_path(())
    numerical_settings: NumericalSettings = NumericalSettings(floating_point_bits=64)

    _method_key = field_validator("method")(validate_declaration_key)

    @model_validator(mode="after")
    def _numerical_precision(self) -> SynthesisRequestSpec:
        if self.numerical_settings.floating_point_bits != 64:
            raise ValueError("Synthesize requires 64-bit floating point.")
        return self


class EvaluationRequestSpec(RequestSpec):
    evaluation_type: Name
    params: SharedSettings = Field(default_factory=dict)


class AnalysisRequestSpec(RequestSpec):
    analysis_type: Name
    params: SharedSettings = Field(default_factory=dict)


class RenderRequestSpec(RequestSpec):
    document: Annotated[FigureDocument | TableDocument, IdentityUntaggedFamily(FigureDocument)]
    names: dict[Name, dict[Name, str]] = Field(default_factory=dict)
    """Names of step-valued labels that the view uses during evaluation."""


type ReportPrintedNames = dict[Name, dict[Name, FigureNames]]


class ReportRequestSpec(RequestSpec):
    document: ReportDocument
    printed_names: ReportPrintedNames = Field(default_factory=dict, exclude_if=lambda names: not names)
    """Printed headings and member names by Report input role and view dataset role."""
    repeat_names: dict[Name, dict[str, str]] = Field(default_factory=dict, exclude_if=lambda names: not names)
    """Each member's printed value name on its block's repeat axis, by Report input role and member key."""
