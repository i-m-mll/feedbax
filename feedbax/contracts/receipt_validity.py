"""Receipt-bound evidence of change and notices of provenance."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import RegistryBinding, SourceDifference, SourcePath
from feedbax.contracts.computation_validity import ComputationChange, PrefixDrift
from feedbax.contracts.request_refs import ContentRef, Name, ReferenceValue, RequestId, Sha256


class RegistryDifference(ReferenceValue):
    kind: Literal["registry"] = "registry"
    before: RegistryBinding
    after: RegistryBinding | None


type CodeDifference = Annotated[SourceDifference | RegistryDifference, Field(discriminator="kind")]

class EnvironmentDifference(ReferenceValue):
    distribution: Name
    before: Name
    after: Name | None


class FileDifference(ReferenceValue):
    kind: Literal["file"] = "file"
    path: SourcePath
    before: Sha256 | None
    after: Sha256 | None
    status: Literal["changed", "indeterminate"] = "changed"


class InputDifference(ReferenceValue):
    kind: Literal["input"] = "input"
    role: Name
    member: Name
    before: ContentRef | None
    after: ContentRef | None
    detail: Name | None = None


class OutputFormDifference(ReferenceValue):
    """An output stored in a form the present code no longer reads, as its receipt records the output's media type."""

    kind: Literal["output_form"] = "output_form"
    role: Name
    before: str
    after: str


type CheckDomain = Literal["code", "environment"]


type EnvironmentChange = Literal[
    "arguments", "rejected_update", "output_shape_or_dtype", "numerical_drift", "nonfinite_outputs",
]
"""What a repeated computation found different under the present environment."""


class CheckOutcome(ReferenceValue):
    """A check's finding. Code that differs names its changes; a repeated prefix names its change and drift."""

    outcome: Literal["equal", "different", "unavailable"]
    detail: Name | None = None
    changes: tuple[ComputationChange, ...] = ()
    change: EnvironmentChange | None = None
    drift: PrefixDrift | None = None


class ValidityCheckEvidence(ReferenceValue):
    code: CheckOutcome | None = None
    environment: CheckOutcome | None = None


class ResultReplay(ReferenceValue):
    """One successful receipt to replay under the present code or environment."""

    store_root: Path
    request_id: RequestId
    receipt: ContentObjectRef
    checks: Annotated[tuple[CheckDomain, ...], Field(min_length=1)]


type ValidityReason = Annotated[FileDifference | InputDifference | OutputFormDifference, Field(discriminator="kind")]
"""Evidence that a result is out of date: an input or a recorded file differs from what its receipt bound, or an
output is stored in a form the present code no longer reads."""


class VersionNotice(ReferenceValue):
    """What differs between the code and environment that made a result and the present ones.

    A notice is provenance: it never puts a result out of date, starts work or blocks a Run.
    """

    code: tuple[CodeDifference, ...] = ()
    outside_computation: tuple[CodeDifference, ...] = ()
    environment: tuple[EnvironmentDifference, ...] = ()
    traced: bool = True


class ReceiptValidity(ReferenceValue):
    receipt: ContentObjectRef
    state: Literal["current", "stale"]
    reasons: tuple[ValidityReason, ...] = ()
