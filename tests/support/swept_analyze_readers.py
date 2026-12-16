"""The project of an Analyze read by another, shared by the tests of their stacks."""

from copy import deepcopy

from tests.support.list_inputs import two_model_definition
from tests.support.map_dims import MASSES


def _definition(*, sweep: bool, reader: str = "single"):
    """An Analyze ``resp`` aligning each Evaluate run of ``conditions``, read whole by the ``analyze`` card."""
    definition = two_model_definition(MASSES)
    documents, steps = definition["documents"], definition["steps"]
    del steps["conditions_b"], steps["report"]
    analysis = documents["velocity-analysis"]["payload"]
    align = analysis["operations"].pop("align")
    del analysis["views"]
    documents["resp-analysis"] = {"label": "Resp", "schema": documents["velocity-analysis"]["schema"], "payload": {
        "inputs": {"states": {"kind": "dataset"}},
        "operations": {"align": deepcopy(align) | {"inputs": {"states": {"input": "states"}}}},
    }}
    steps["resp"] = {"label": "Resp", "kind": "analyze", "base": {"document": "resp-analysis"},
                     "inputs": {"states": {"step": "conditions"}}}
    if sweep:
        steps["resp"]["sweep"] = {"axes": {"network": {"label": "Network", "input": "states"}}}
    analysis["operations"]["summarize"]["inputs"]["dataset"] = {"input": "states"}
    binding = {"step": "resp", "element": "align", "product": "velocity"}
    steps["analyze"]["inputs"]["states"] = binding if reader == "single" else [binding]
    if reader == "axis":
        steps["analyze"]["sweep"] = {"axes": {"each": {"input": "states"}}}
    return definition
