"""Feedbax's compound operations, written as Analysis documents from its general operations."""

from pydantic import JsonValue

from feedbax.analysis.packaged_documents import analysis_document


@analysis_document(name="align-to-direction", label="Align to direction")
def align_to_direction() -> JsonValue:
    """The components of a vector along a direction and across it, positive counterclockwise.

    Place it with ``vector`` and ``direction`` wired to datasets, and name each one's variable with a difference at
    ``/operations/align/params/names/vector/variable`` and ``.../direction/variable``.
    """
    return {
        "inputs": {"vector": {"kind": "dataset"}, "direction": {"kind": "dataset"}},
        "operations": {"align": {
            "label": "Along and across",
            "operation": "feedbax.compute",
            "params": {
                "values": {
                    "unit": "direction / norm(direction)",
                    "along": "dot(vector, unit)",
                    "across": "cross(unit, vector)",
                },
                "names": {
                    "vector": {"variable": "vector"},
                    "direction": {"input": "direction", "variable": "direction"},
                },
            },
            "inputs": {"dataset": {"input": "vector"}, "direction": {"input": "direction"}},
        }},
        "outputs": {"aligned": {"element": "align", "product": "values"}},
    }


@analysis_document(name="change-against-the-undisturbed-trial", label="Change against the undisturbed trial")
def change_against_the_undisturbed_trial() -> JsonValue:
    """Every float variable of each trial less that of its undisturbed trial.

    Place it with differences at ``/operations/change/params/baseline/coordinate`` for the coordinate that names a
    trial's disturbance, and ``/operations/change/params/pair_by`` for the coordinates a trial shares with its baseline.
    """
    return {
        "inputs": {"dataset": {"kind": "dataset"}},
        "operations": {"change": {
            "label": "Change",
            "operation": "feedbax.difference",
            "params": {"baseline": {"coordinate": "entry", "value": "undisturbed"}},
            "inputs": {"dataset": {"input": "dataset"}},
        }},
        "outputs": {"change": {"element": "change", "product": "difference"}},
    }
