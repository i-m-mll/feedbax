"""The run key of a saved plan row."""

import json


def plan_run_key(variant: str, step: str, row: str) -> str:
    return json.dumps((variant, step, row), separators=(",", ":"))
