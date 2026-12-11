"""Reading a Problem as it arrives in JSON: a refusal record whose place is under ``at``."""

from typing import Any


def placed(problem: dict[str, Any], member: str) -> Any:
    """``problem``'s place member, ``None`` when the record omits it."""
    return problem.get("at", {}).get(member)
