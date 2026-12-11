"""The exception families not yet converted to declared codes, each as the refusal it crosses a boundary as.

Both boundaries read it: the HTTP handler (``feedbax.web.boundary``) and the command route. Each entry is a function
from the exception to its record, so one class may give more than one code. R8 empties it, and R5 removes the Host's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache

from feedbax.contracts.refusal import (
    CannotRunRequest, HostRefused, HostUnavailable, InvalidProjectInput, JobConflicted, Place, ProjectInvalid, Refusal,
    Refused, RuleRefused, SessionRefused,
)

_HOST_UNAVAILABLE = frozenset({"unavailable", "disconnected", "protocol_version", "runtime_unavailable"})


def _read_error(error) -> Refusal:
    return InvalidProjectInput(detail=error.message, at=Place(file=error.source))


def _project_invalid(error: Exception) -> Refusal:
    from feedbax.contracts.project_io import ProjectReadError

    cause = error.__cause__
    return _read_error(cause) if isinstance(cause, ProjectReadError) else ProjectInvalid(detail=str(error))


def _host(error) -> Refusal:
    record = HostUnavailable if error.code in _HOST_UNAVAILABLE else HostRefused
    return record(host_code=error.code, detail=str(error))


@cache
def _families() -> Mapping[type[BaseException], Callable[..., Refusal]]:
    from feedbax.contracts.authored_arrays import AuthoredArrayBudgetError
    from feedbax.contracts.canonical_json import CanonicalJsonError
    from feedbax.contracts.project_io import ProjectReadError
    from feedbax.contracts.rollout import CannotRun
    from feedbax.contracts.run_rule import RuleRefusal
    from feedbax.host import HostError
    from feedbax.jobs import JobConflict
    from feedbax.orchestration.session import SessionError
    from feedbax.project_folder import ProjectFolderInvalid

    return {
        ProjectFolderInvalid: _project_invalid,
        CanonicalJsonError: lambda error: ProjectInvalid(detail=str(error)),
        AuthoredArrayBudgetError: lambda error: ProjectInvalid(detail=str(error)),
        ProjectReadError: _read_error,
        JobConflict: lambda error: JobConflicted(detail=str(error)),
        RuleRefusal: lambda error: RuleRefused(detail=str(error)),
        CannotRun: lambda error: CannotRunRequest(detail=str(error)),
        HostError: _host,
        SessionError: lambda error: SessionRefused(detail=str(error)),
    }


def family_refused(error: BaseException) -> Refused | None:
    """``error`` as its family's refusal, or None when its class is in no family."""
    families = _families()
    for kind in type(error).__mro__:
        if (record := families.get(kind)) is not None:
            return Refused(record(error))
    return None
