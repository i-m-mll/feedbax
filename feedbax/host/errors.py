"""The Host's error reply, both ways: ``{"error": {"refusals": [...]}}`` for a call it refused, and
``{"error": {"defect": ref}}`` for one it failed on, whose cause it logged under the ref."""

from __future__ import annotations

from typing import cast

from pydantic import TypeAdapter

from feedbax.contracts.refusal import AnyRefusal, Refused, defect_ref
from feedbax.host.protocol import HostDefect, JsonObject

_REFUSALS = TypeAdapter(list[AnyRefusal])


def refused_reply(refused: Refused) -> JsonObject:
    return {"error": {"refusals": _REFUSALS.dump_python(list(refused.refusals), mode="json")}}


def defect_reply(error: BaseException, during: str) -> JsonObject:
    """The reply to a call that failed with ``error``, logged under a new ref; a call the protocol does not allow
    is one."""
    return {"error": {"defect": defect_ref(error, during)}}


def failure(error: JsonObject) -> Exception:
    """What an error reply raises: the refusals it states, or the Host's defect."""
    if "defect" in error:
        return HostDefect(cast(str, error["defect"]))
    return Refused(*_REFUSALS.validate_python(error["refusals"]))
