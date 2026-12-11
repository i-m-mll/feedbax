"""Refusals: declared codes, and validation failures read as refusals at their places."""

from typing import Literal

import pytest
from pydantic import BaseModel, Field, ValidationError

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
