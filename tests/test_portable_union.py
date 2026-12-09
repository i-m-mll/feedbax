"""validate_effective keeps each member of a union of settings models."""

from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from feedbax.contracts.portable import validate_effective


class LowRank(BaseModel):
    form: Literal["low_rank"] = "low_rank"
    rank: int = 1


class Full(BaseModel):
    form: Literal["full"] = "full"


class Gain(BaseModel):
    form: Literal["gain"] = "gain"
    scale: float = 1.0


class Settings(BaseModel):
    modulation: Annotated[LowRank | Full | Gain, Field(discriminator="form")]
    plain: LowRank | Gain | None = None


@pytest.mark.parametrize(
    ("raw", "member"),
    [
        ({"form": "low_rank", "rank": 3}, LowRank(rank=3)),
        ({"form": "full"}, Full()),
        ({"form": "gain", "scale": 2.0}, Gain(scale=2.0)),
    ],
)
def test_each_member_of_a_discriminated_union_survives_validation(raw, member):
    """Caught: a value of a later member was projected onto the first, and failed on its fields."""
    assert validate_effective(Settings, {"modulation": raw}).modulation == member


def test_an_undiscriminated_union_keeps_its_member():
    """Caught: the same projection without a discriminator."""
    assert validate_effective(Settings, {"modulation": {"form": "full"}, "plain": {"form": "gain", "scale": 0.5}}).plain == Gain(scale=0.5)
