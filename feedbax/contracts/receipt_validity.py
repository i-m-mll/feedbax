"""Receipt-bound evidence of change and notices of provenance."""

from typing import Annotated, Literal

from pydantic import Field

from feedbax.contracts.artifact_custody import ContentObjectRef
from feedbax.contracts.code_validity import RegistryBinding, SourceDifference, SourcePath
from feedbax.contracts.request_refs import ContentRef, Name, ReferenceValue, Sha256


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
