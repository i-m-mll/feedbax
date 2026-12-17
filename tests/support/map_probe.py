"""Operations whose ports take one member, or the dimensions a parameter lists, of what is bound."""

from typing import Annotated

from pydantic import Field

from feedbax.analysis.operations import DatasetOutput, operation
from feedbax.builtins.operations import (
    _STATES, _VELOCITY, AlignedVelocityParameters, aligned_velocity,
)
from feedbax.builtins.summary_operations import SummaryParameters, _summary_port, summarize
from feedbax.contracts.operation import DatasetInputPort, DatasetPort, WholeDimensions
from feedbax.dataset import Dataset


class TrialSummaryParameters(SummaryParameters):
    variable: str = "parallel_velocity"
    over: tuple[str, ...] = ("trial",)


_SUMMARY = _summary_port({"dataset": _VELOCITY}, TrialSummaryParameters(ddof=0))
assert isinstance(_SUMMARY, DatasetPort)


class WholeParameters(AlignedVelocityParameters):
    whole: list[str] = Field(
        default_factory=list, description="Label dimensions each request takes whole.",
        json_schema_extra={"feedbax": {"static": True}},
    )


@operation(settings=AlignedVelocityParameters, label="Align each")
def align_each(
    states: Annotated[Dataset, _STATES.model_copy(update={"takes": "one"})],
    params: AlignedVelocityParameters,
) -> Annotated[Dataset, DatasetOutput("velocity", _VELOCITY, label="Aligned velocity")]:
    return aligned_velocity(states, params)


@operation(settings=WholeParameters, label="Align over")
def align_over(
    states: Annotated[Dataset, _STATES.model_copy(update={"takes": WholeDimensions(parameter="whole")})],
    params: WholeParameters,
) -> Annotated[Dataset, DatasetOutput("velocity", _VELOCITY, label="Aligned velocity")]:
    return aligned_velocity(states, AlignedVelocityParameters.model_validate(params.model_dump(exclude={"whole"})))


@operation(settings=TrialSummaryParameters, label="Summarize each")
def summarize_each(
    dataset: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Velocity", **_VELOCITY.model_dump(), takes="one")],
    params: TrialSummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Velocity summary")]:
    return summarize(dataset, params)


@operation(settings=TrialSummaryParameters, label="Pair")
def pair(
    left: Annotated[Dataset, _STATES.model_copy(update={"label": "Left", "selected_variables": {}})],
    right: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Right", **_VELOCITY.model_dump())],
    params: TrialSummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Velocity summary")]:
    return summarize(right, params)


@operation(settings=TrialSummaryParameters, label="Pair by left")
def pair_left(
    left: Annotated[Dataset, _STATES.model_copy(update={"label": "Left", "selected_variables": {}})],
    right: Annotated[Dataset, DatasetInputPort(kind="dataset", label="Right", **_VELOCITY.model_dump())],
    params: TrialSummaryParameters,
) -> Annotated[Dataset, DatasetOutput("summary", _SUMMARY, label="Velocity summary", carries="left")]:
    return summarize(right, params)


@operation(settings=WholeParameters, label="Pair over")
def pair_over(
    network: Annotated[Dataset, _STATES.model_copy(update={
        "label": "Network", "selected_variables": {}, "takes": WholeDimensions(parameter="whole"),
    })],
    reference: Annotated[Dataset, _STATES.model_copy(update={
        "label": "Reference", "selected_variables": {}, "takes": WholeDimensions(parameter="whole"),
    })],
    params: WholeParameters,
) -> Annotated[Dataset, DatasetOutput("velocity", _VELOCITY, label="Aligned velocity", carries="network")]:
    return aligned_velocity(network, AlignedVelocityParameters.model_validate(params.model_dump(exclude={"whole"})))
