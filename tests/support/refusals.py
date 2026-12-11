"""Reading Problems and refusals as they arrive in JSON: records whose place is under ``at``."""

import json
from typing import Any

from feedbax.contracts.refusal import Refusal, declared_refusals


def placed(problem: dict[str, Any], member: str) -> Any:
    """``problem``'s place member, ``None`` when the record omits it."""
    return problem.get("at", {}).get(member)


def written_refusals(text: str) -> list[Refusal]:
    """Each line of ``text`` as the declared record its code names."""
    return [declared_refusals()[json.loads(line)["code"]].model_validate_json(line) for line in text.splitlines()]
